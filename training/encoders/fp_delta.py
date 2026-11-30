"""GPU parity (FP32 shipped module vs training orig_fp32.npz) and FP16-vs-FP32 deltas on the fold-0 validation images (pool images only).
K4 uses the fold-0 out-of-fold CT/SS logits from oof.csv plus the shipped E1/E2 modules. Usage: fp_delta.py PKG BUNDLE_DIR RUNS POOL MANIFEST OOF OUT.json"""
import csv, json, sys, time
from pathlib import Path
import numpy as np, torch
pkg, bdir, runs, pool, manifest, oof, outp = sys.argv[1:8]; sys.path.insert(0, pkg); sys.dont_write_bytecode = True
torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False; torch.backends.cudnn.deterministic = True
from deepfake_core_x1 import decode_rgb, to_tensor
from deepfake_encoders import MEMBERS, Fp16Autocast, load_encoder
def auc(y, s):
    o = np.argsort(s, kind='mergesort'); r = np.empty(len(s)); r[o] = np.arange(1, len(s) + 1)
    for v in np.unique(s[np.unique(s, return_counts=True)[1].argmax():][:0]): pass
    from scipy.stats import rankdata
    r = rankdata(s); n1 = y.sum(); n0 = len(y) - n1; return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))
sig = lambda z: 1 / (1 + np.exp(-z))
rel = {r['image_id']: r['relative_path'] for r in csv.DictReader(open(manifest))}
O = {r['image_id']: r for r in csv.DictReader(open(oof))}
res = {}; L32 = {}; L16 = {}; dev = torch.device('cuda')
ref0 = np.load(Path(runs) / 'E1_f0' / 'orig_fp32.npz'); ids = ref0['image_ids'].tolist()
x_cache = [torch.stack([to_tensor(decode_rgb(Path(pool) / rel[i])) for i in ids[s:s + 64]]) for s in range(0, len(ids), 64)]
for m in ('E1', 'E2'):
    ref = np.load(Path(runs) / f'{m}_f0' / 'orig_fp32.npz'); assert ref['image_ids'].tolist() == ids
    net = load_encoder(Path(bdir) / 'encoders' / MEMBERS[m]['file'], m, dev)[0]
    for tag, mod, store in (('fp32', net, L32), ('fp16', Fp16Autocast(net), L16)):
        t = time.perf_counter(); out = []
        with torch.inference_mode():
            for x in x_cache: out += mod(x.to(dev)).reshape(-1).double().cpu().tolist()
        store[m] = np.array(out); res[f'{m}_{tag}_seconds'] = time.perf_counter() - t
    d = np.abs(L32[m] - ref['logits']); res[f'{m}_fp32_vs_training_orig_fp32'] = dict(max_abs_logit_diff=float(d.max()), mean=float(d.mean()), passed_tol_1e4=bool(d.max() <= 1e-4))
    del net; torch.cuda.empty_cache()
y = np.array([int(O[i]['label']) for i in ids]); ct = np.array([float(O[i]['logit_ct']) for i in ids]); ss = np.array([float(O[i]['logit_ss']) for i in ids])
def cmp(name, a, b):
    pa, pb = sig(a), sig(b)
    res[name] = dict(max_abs_prob_diff=float(np.abs(pa - pb).max()), label_flips=int(((pa >= .5) != (pb >= .5)).sum()), auc_fp32=auc(y, pb), auc_fp16=auc(y, pa),
                     dAUC=auc(y, pa) - auc(y, pb))
for m in ('E1', 'E2'): cmp(f'{m}_fp16_vs_fp32', L16[m], L32[m])
cmp('K4_fp16_vs_fp32', (ct + ss + L16['E1'] + L16['E2']) / 4, (ct + ss + L32['E1'] + L32['E2']) / 4)
cmp('K3_fp16_vs_fp32', (L16['E1'] + L16['E2']) / 2, (L32['E1'] + L32['E2']) / 2)
res['n_images'] = len(ids); json.dump(res, open(outp, 'w'), indent=1); print(json.dumps(res, indent=1))

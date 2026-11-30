"""Member-level parity: shipped deepfake_encoders.py + deepfake_core_x1.py preprocessing vs the training run's orig_fp32.npz (fold-0 validation, FP32).
Pool/training images only (ids come from the run's own npz). Usage: parity_check.py --pkg DIR_WITH_SHIPPED_CODE --bundle_dir DIR_WITH_encoders/ --run RUNS/E1_f0 --member E1 --pool_dir P --manifest M [--n N] [--device cuda]"""
import argparse, csv, json, sys, time
from pathlib import Path
import numpy as np, torch
ap = argparse.ArgumentParser()
for k in ('pkg', 'bundle_dir', 'run', 'member', 'pool_dir', 'manifest'): ap.add_argument('--' + k, required=True)
ap.add_argument('--n', type=int, default=0); ap.add_argument('--device', default='cuda'); ap.add_argument('--tol', type=float, default=1e-4)
a = ap.parse_args(); sys.path.insert(0, a.pkg); sys.dont_write_bytecode = True
torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False; torch.backends.cudnn.benchmark = False; torch.backends.cudnn.deterministic = True
from deepfake_core_x1 import decode_rgb, to_tensor
from deepfake_encoders import MEMBERS, load_encoder
ref = np.load(Path(a.run) / 'orig_fp32.npz', allow_pickle=False); ids = ref['image_ids'].tolist(); R = ref['logits'].astype(np.float64)
if a.n: ids, R = ids[:a.n], R[:a.n]
rel = {r['image_id']: r['relative_path'] for r in csv.DictReader(open(a.manifest))}
model, meta = load_encoder(Path(a.bundle_dir) / 'encoders' / MEMBERS[a.member]['file'], a.member, torch.device(a.device))
out = []; t = time.perf_counter()
with torch.inference_mode():
    for s in range(0, len(ids), 64):
        x = torch.stack([to_tensor(decode_rgb(Path(a.pool_dir) / rel[i])) for i in ids[s:s + 64]]).to(a.device)
        out.extend(model(x).reshape(-1).double().cpu().tolist())
L = np.asarray(out); d = np.abs(L - R)
res = dict(member=a.member, run=a.run, device=a.device, n=len(ids), max_abs_logit_diff=float(d.max()), mean_abs_logit_diff=float(d.mean()),
           max_abs_prob_diff=float(np.abs(1 / (1 + np.exp(-L)) - 1 / (1 + np.exp(-R))).max()), label_flips=int(((L > 0) != (R > 0)).sum()),
           tol=a.tol, passed=bool(d.max() <= a.tol), seconds=time.perf_counter() - t, source_checkpoint_sha256=meta['source_checkpoint_sha256'])
print(json.dumps(res))

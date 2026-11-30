"""Encoder member trainer (recipe as described in README.md and the technical report).
E1 = OpenAI CLIP ViT-L/14 (timm vit_large_patch14_clip_224.openai): LayerNorm-only tuning + linear head on the L2-normalised pooled feature.
E2 = DINOv2 ViT-L/14 reg4 (timm vit_large_patch14_reg4_dinov2.lvd142m, img_size 224): LoRA r16/alpha32 on attn.qkv + attn.proj, LayerNorms, linear head.
Data, folds, augmentation (e1_transforms.training_view via train_p1.FitSet), GCE q=0.7 loss, the 54-condition v1 evaluation seeds and
predictions.npz keys are the shipped CT/SS pipeline's (train_p1 / deepfake_core / e1_*), so J04 is computed exactly as for the baseline.
Inputs arrive ImageNet-normalised (deepfake_core.to_tensor); the model re-normalises internally to its own mean/std.
Documented deviations from the base trainer (STATUS.md): no EMA (plan), no hflip/selection payload, 54-condition eval under fp16 autocast
with the original view ALSO evaluated in FP32 (orig_fp32.npz; feeds gate E-G4)."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import argparse, csv, gc, hashlib, json, math, random, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE / 'scripts'))
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
import timm
import train_p1 as T
from deepfake_core import decode_rgb, to_tensor
from e1_transforms import conditions as v1_conditions, stable_seed, transform as v1_transform
from e1_metrics import auc, sigmoid64, summarize

MANIFEST_HASH = '30f7bb575793da6ab0b119abdaa96b8377bc44645de134035517a09bc0f75c85'
IMNET_MEAN, IMNET_STD = (.485, .456, .406), (.229, .224, .225)
MEMBERS = {
    'E1': dict(timm_id='vit_large_patch14_clip_224.openai', kw={}, tuning='ln', feat_l2=True, lr_body=3e-4, lr_head=1e-3),
    'E2': dict(timm_id='vit_large_patch14_reg4_dinov2.lvd142m', kw={'img_size': 224}, tuning='lora', feat_l2=False, lr_body=2e-4, lr_head=1e-3),
}
RECIPE = dict(epochs=10, warmup_epochs=1, train_batch_size=32, eval_batch_size=64, head_wd=.01, lora_wd=.01, ln_wd=0., loss='gce_q07', seed=17,
              lora_r=16, lora_alpha=32, amp_init_scale=128.)


def emit(tag, value): print(tag + ' ' + json.dumps(value, default=str), flush=True)


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 22), b''): h.update(chunk)
    return h.hexdigest()


class LoRALinear(nn.Module):
    def __init__(self, base, r, alpha):
        super().__init__(); self.base = base; self.scale = alpha / r
        self.lora_a = nn.Parameter(torch.empty(r, base.in_features)); self.lora_b = nn.Parameter(torch.zeros(base.out_features, r))
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))
    def forward(self, x): return self.base(x) + F.linear(F.linear(x, self.lora_a), self.lora_b) * self.scale


class EncoderMember(nn.Module):
    def __init__(self, member, pretrained=True):
        super().__init__(); spec = MEMBERS[member]; self.member = member; self.feat_l2 = spec['feat_l2']
        self.body = timm.create_model(spec['timm_id'], pretrained=pretrained, num_classes=0, **spec['kw'])
        cfg = self.body.pretrained_cfg; mean, std = cfg['mean'], cfg['std']
        # x_in = (raw-IMNET_MEAN)/IMNET_STD  ->  x_model = (raw-mean)/std = x_in*a + b
        a = torch.tensor(IMNET_STD) / torch.tensor(std); b = (torch.tensor(IMNET_MEAN) - torch.tensor(mean)) / torch.tensor(std)
        self.register_buffer('re_a', a[:, None, None].clone()); self.register_buffer('re_b', b[:, None, None].clone())
        for p in self.body.parameters(): p.requires_grad_(False)
        if spec['tuning'] == 'lora':
            for blk in self.body.blocks:
                blk.attn.qkv = LoRALinear(blk.attn.qkv, RECIPE['lora_r'], RECIPE['lora_alpha'])
                blk.attn.proj = LoRALinear(blk.attn.proj, RECIPE['lora_r'], RECIPE['lora_alpha'])
        for m in self.body.modules():
            if isinstance(m, nn.LayerNorm):
                for p in m.parameters(): p.requires_grad_(True)
        self.head = nn.Linear(self.body.num_features, 1)
        nn.init.zeros_(self.head.bias)
    def forward(self, x):
        f = self.body(x * self.re_a + self.re_b)
        if self.feat_l2: f = F.normalize(f.float(), dim=-1)  # unit norm (GenD-style)
        return self.head(f).reshape(-1)


def param_groups(model, member):
    spec = MEMBERS[member]; ln, lora, head = [], [], []
    for n, p in model.named_parameters():
        if not p.requires_grad: continue
        if n.startswith('head.'): head.append(p)
        elif 'lora_' in n: lora.append(p)
        else: ln.append(p)
    groups = [dict(params=ln, lr=spec['lr_body'], weight_decay=RECIPE['ln_wd'], name='layernorm'),
              dict(params=head, lr=spec['lr_head'], weight_decay=RECIPE['head_wd'], name='head')]
    if lora: groups.append(dict(params=lora, lr=spec['lr_body'], weight_decay=RECIPE['lora_wd'], name='lora'))
    for g in groups: g['base_lr'] = g['lr']
    counts = {g['name']: sum(p.numel() for p in g['params']) for g in groups}
    return groups, counts


def trainable_state(model): return {n: p.detach().cpu().clone() for n, p in model.named_parameters() if p.requires_grad}


def base_weight_file(member):
    from huggingface_hub import hf_hub_download
    for name in ('model.safetensors', 'pytorch_model.bin'):
        try: return Path(hf_hub_download('timm/' + MEMBERS[member]['timm_id'], name))
        except Exception: pass
    raise FileNotFoundError('base weights not in HF cache')


@torch.inference_mode()
def logits_for(model, images, bs, device, fp16):
    model.eval(); out = []
    for s in range(0, len(images), bs):
        x = torch.stack([to_tensor(a) for a in images[s:s + bs]]).to(device)
        with torch.autocast('cuda', dtype=torch.float16, enabled=fp16 and device == 'cuda'):
            z = model(x).reshape(-1).float()
        if not torch.isfinite(z).all(): raise ValueError('Non-finite validation logits')
        out.extend(z.cpu().tolist())
    return np.asarray(out, dtype=np.float64)


def load_pool(manifest, pool_dir, check_hash=True):
    if check_hash and sha256(manifest) != MANIFEST_HASH: raise ValueError('Pool manifest changed')
    rows = list(csv.DictReader(open(manifest, newline='')))
    if len(rows) != 5950 or any(r['partition'] != 'pool' for r in rows): raise ValueError('Pool membership')
    g = {}
    for r in rows:
        if g.setdefault(r['group_id'], r['fold']) != r['fold']: raise ValueError('Group crosses folds')
    with ThreadPoolExecutor(8) as ex:
        arrays = np.stack(list(ex.map(lambda r: decode_rgb(pool_dir / r['relative_path']), rows)))
    return rows, arrays


def run(args):
    member, device = args.member, args.device; cuda = device == 'cuda'
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False; torch.backends.cudnn.deterministic = True
    torch.set_num_threads(8)
    fit_name = f"{member}_f{args.fold}" + ('_smoke' if args.smoke else '')
    final = Path(args.out) / fit_name
    if final.exists(): emit('SKIP_EXISTS', str(final)); return
    if cuda:
        used = [int(x) for x in os.popen('nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits').read().split()]
        if used and used[0] > 1500: raise RuntimeError(f'GPU busy at start: {used} MiB')
    t0 = time.perf_counter()
    rows, arrays = load_pool(Path(args.manifest), Path(args.pool_dir), check_hash=not args.smoke)
    labels = np.array([int(r['label']) for r in rows]); folds = np.array([int(r['fold']) for r in rows])
    if args.fold == 'all': fit_ix, val_ix = np.arange(len(rows)), np.array([], dtype=int); fold_num = -1
    else:
        fold_num = int(args.fold); val_ix = np.flatnonzero(folds == fold_num); fit_ix = np.flatnonzero(folds != fold_num)
        if {rows[i]['group_id'] for i in fit_ix} & {rows[i]['group_id'] for i in val_ix}: raise ValueError('Group leakage')
    epochs = RECIPE['epochs']; max_steps = None; cs = v1_conditions()
    if args.smoke:
        rng = np.random.default_rng(0); fit_ix = rng.choice(fit_ix, 48, replace=False)
        val_ix = val_ix[:args.smoke_val] if len(val_ix) else val_ix; epochs = 1; max_steps = 2
    seed = RECIPE['seed']; torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
    model = EncoderMember(member, pretrained=True).to(device)
    groups, counts = param_groups(model, member)
    opt = torch.optim.AdamW(groups, lr=1e-3)
    scaler = torch.amp.GradScaler('cuda', init_scale=RECIPE['amp_init_scale'], enabled=cuda)
    ds = T.FitSet(arrays, rows, fit_ix, max(fold_num, 0) if args.fold != 'all' else 'all', seed)
    emit('ENC_START', dict(member=member, fold=args.fold, fit=len(fit_ix), val=len(val_ix), trainable=counts, device=device))
    curves = []; step = 0; train_s = 0.
    steps_per_epoch = math.ceil(len(fit_ix) / RECIPE['train_batch_size'])
    for epoch in range(epochs):
        tick = time.perf_counter(); ds.epoch = epoch; model.train()
        gen = torch.Generator().manual_seed(seed + max(fold_num, 9) * 1000 + epoch)
        loader = DataLoader(ds, batch_size=RECIPE['train_batch_size'], shuffle=True, num_workers=args.workers, pin_memory=cuda, generator=gen,
                            persistent_workers=False)
        tot = 0.; seen = 0; skipped = 0
        for b, (x, y) in enumerate(loader):
            prog = epoch + (b + 1) / steps_per_epoch; W = RECIPE['warmup_epochs']
            factor = .1 + .9 * prog / W if prog <= W else .5 * (1 + math.cos(math.pi * (prog - W) / (RECIPE['epochs'] - W)))
            for g in opt.param_groups: g['lr'] = g['base_lr'] * factor
            x = x.to(device, non_blocking=True); y = y.float().to(device, non_blocking=True); opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda', dtype=torch.float16, enabled=cuda):
                z = model(x).reshape(-1)
            loss = T.training_loss(z.float(), y, RECIPE['loss'])
            if not torch.isfinite(loss): raise ValueError('Non-finite training loss')
            before = scaler.get_scale(); scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            if cuda and scaler.get_scale() < before: skipped += 1
            tot += float(loss.detach()) * len(y); seen += len(y); step += 1
            if max_steps and step >= max_steps: break
        if cuda: torch.cuda.synchronize()
        sec = time.perf_counter() - tick; train_s += sec
        if skipped > max(2, .05 * steps_per_epoch): raise ValueError('Too many non-finite AMP steps')
        row = dict(epoch=epoch + 1, loss=tot / seen, train_seconds=sec, steps=step, amp_skipped=skipped, last_lr=opt.param_groups[0]['lr'])
        curves.append(row); emit('ENC_EPOCH', row)
    stage = final.parent / ('.staging-' + fit_name); stage.mkdir(parents=True, exist_ok=True)
    ckpt = stage / 'checkpoint.pt'
    torch.save(dict(schema='encoder-member-v1', member=member, timm_id=MEMBERS[member]['timm_id'], timm_kwargs=MEMBERS[member]['kw'],
                    tuning=MEMBERS[member]['tuning'], recipe=RECIPE, spec={k: v for k, v in MEMBERS[member].items()},
                    trainable_state=trainable_state(model), input_normalization='imagenet', input_size=224, fold=args.fold), ckpt)
    base_file = base_weight_file(member)
    summary = dict(member=member, fold=args.fold, fit_images=len(fit_ix), validation_images=len(val_ix), epochs=epochs, recipe=RECIPE,
                   timm_id=MEMBERS[member]['timm_id'], base_weights_file=base_file.name, base_weights_sha256=sha256(base_file),
                   base_weights_bytes=base_file.stat().st_size, trainable=counts, train_seconds=train_s, timm=timm.__version__, torch=torch.__version__,
                   checkpoint_sha256=sha256(ckpt), smoke=bool(args.smoke))
    if len(val_ix):
        ev = time.perf_counter(); val_arrays = arrays[val_ix]; ids = [rows[i]['image_id'] for i in val_ix]
        logits = np.empty((len(cs), len(val_ix)), dtype=np.float64)
        with ThreadPoolExecutor(8) as ex:
            for ci, c in enumerate(cs):
                imgs = list(ex.map(lambda p: v1_transform(p[0], c['operator'], c['severity'], stable_seed('eval:20261031:' + p[1] + ':' + c['name'])),
                                   zip(val_arrays, ids)))
                logits[ci] = logits_for(model, np.stack(imgs), RECIPE['eval_batch_size'], device, fp16=True)
                if ci % 10 == 0: emit('ENC_EVAL', dict(condition=ci, of=len(cs), name=c['name']))
        orig32 = logits_for(model, val_arrays, RECIPE['eval_batch_size'], device, fp16=False)
        scores = sigmoid64(logits); metrics = summarize(labels[val_ix], scores, cs)
        p16, p32 = sigmoid64(logits[0]), sigmoid64(orig32)
        prec = dict(max_abs_prob_diff=float(np.max(np.abs(p16 - p32))), label_flips=int(((p16 >= .5) != (p32 >= .5)).sum()),
                    auc_fp16=auc(labels[val_ix], p16), auc_fp32=auc(labels[val_ix], p32))
        np.savez_compressed(stage / 'predictions.npz', probabilities=scores, logits=logits, raw_original_probabilities=scores[0].copy(), y=labels[val_ix],
                            image_ids=np.array(ids), group_ids=np.array([rows[i]['group_id'] for i in val_ix]),
                            condition_names=np.array([c['name'] for c in cs]), condition_weights=np.array([c['weight'] for c in cs]))
        np.savez_compressed(stage / 'orig_fp32.npz', logits=orig32, image_ids=np.array(ids))
        summary.update(final_metrics=metrics, eval_precision='54 conditions fp16 autocast; original also fp32', precision_check=prec,
                       evaluation_seconds=time.perf_counter() - ev)
        emit('ENC_METRICS', dict(original_auc=metrics['original_auc'], J04=metrics['J04'], robust=metrics['robust_auc_proxy'], precision=prec))
    summary.update(wall_seconds=time.perf_counter() - t0, peak_allocated_mib=torch.cuda.max_memory_allocated() / 2**20 if cuda else None)
    json.dump(curves, open(stage / 'curves.json', 'w'), indent=1); json.dump(summary, open(stage / 'summary.json', 'w'), indent=1, default=str)
    json.dump({p.name: sha256(p) for p in stage.iterdir()}, open(stage / 'receipt.json', 'w'), indent=1)
    stage.rename(final); emit('ENC_DONE', dict(fit=fit_name, wall=summary['wall_seconds']))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--member', choices=list(MEMBERS), required=True); ap.add_argument('--fold', choices=['0', '1', '2', '3', '4', 'all'], required=True)
    ap.add_argument('--out', required=True); ap.add_argument('--manifest', required=True); ap.add_argument('--pool_dir', required=True)
    ap.add_argument('--device', default='cuda', choices=['cuda', 'cpu']); ap.add_argument('--workers', type=int, default=6)
    ap.add_argument('--smoke', action='store_true'); ap.add_argument('--smoke_val', type=int, default=6)
    run(ap.parse_args())


if __name__ == '__main__': main()

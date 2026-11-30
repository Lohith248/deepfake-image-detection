"""Grad-CAM for both CT_SS members on a fixed out-of-fold image set (experiments/gradcam_selection_v1.json).
Uses the fold-0 development checkpoints, so every image is unseen by the model that explains it. Each member's map explains the
ensemble's predicted class (fake logit for predicted fake, negative logit for predicted real). Maps show sensitivity, not causality."""
import base64
import hashlib
import io
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import torch
import torch.nn.functional as F
from deepfake_core_x1 import load_bundle, decode_rgb, to_tensor

MEMBERS = [('convnext_tiny', Path.home() / 'deepfake_hackathon/p1-20261031-v2/results/p2_f0_convnext_tiny_s17_gce_q07/checkpoint.pt',
            'd371276b7bf42ef7fb9d1b4f2c38a09dae590f7555f24675ecc95ff1715ba067'),
           ('swin_s', Path.home() / 'x1/x1-timing-ctss-v1/members/x1_f0_swin_s_s17_gce_q07.pt',
            '5d579bed2c2e0341098a0370ef05f7befde6c2f381504c699eb73fabf96d045c')]


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def gradcam(model, architecture, x, sign):
    store = {}

    def keep(module, inputs, output):
        output.retain_grad()
        store['a'] = output

    handle = model.features[-1].register_forward_hook(keep)
    try:
        model.zero_grad(set_to_none=True)
        z = model(x).reshape(-1)
        (z * sign).sum().backward()
    finally:
        handle.remove()
    a, g = store['a'].detach(), store['a'].grad.detach()
    if architecture.startswith('swin'):
        a, g = a.permute(0, 3, 1, 2), g.permute(0, 3, 1, 2)
    cam = F.relu((g.mean((2, 3), keepdim=True) * a).sum(1, keepdim=True))
    cam = F.interpolate(cam, size=(224, 224), mode='bilinear', align_corners=False)[:, 0]
    peak = cam.flatten(1).max(1).values.clamp_min(1e-12)[:, None, None]
    return (cam / peak).cpu().numpy(), z.detach().double().cpu().numpy()


def main():
    selection = json.loads((ROOT / 'experiments' / 'gradcam_selection_v1.json').read_text())
    images = selection['images']
    x = torch.stack([to_tensor(decode_rgb(ROOT / 'images' / (item['image_id'] + '.jpg'))) for item in images]).cuda()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    models, logits = [], []
    for architecture, path, digest in MEMBERS:
        if sha256(path) != digest: raise ValueError('Fold-0 checkpoint changed: ' + architecture)
        loaded, _ = load_bundle(path, torch.device('cuda'))
        models.append(loaded[0])
        with torch.no_grad():
            logits.append(loaded[0](x).reshape(-1).double().cpu().numpy())
    ensemble = 1 / (1 + np.exp(-np.mean(logits, axis=0)))
    sign = torch.tensor(np.where(ensemble >= .5, 1., -1.), dtype=torch.float32, device='cuda')
    cams = []
    for (architecture, _, _), model in zip(MEMBERS, models):
        cam, z = gradcam(model, architecture, x.clone().requires_grad_(False), sign)
        if not np.allclose(z, logits[len(cams)], atol=1e-4): raise ValueError('Grad-CAM forward differs from evaluation forward')
        cams.append(cam)
    cams = np.stack(cams, 1).astype(np.float32)
    if not np.isfinite(cams).all(): raise ValueError('Non-finite maps')
    buffer = io.BytesIO()
    np.savez_compressed(buffer, cams=cams, member_logits=np.stack(logits, 1), ensemble_probability=ensemble,
                        image_ids=np.array([i['image_id'] for i in images]), categories=np.array([i['category'] for i in images]),
                        labels=np.array([i['label'] for i in images]), members=np.array([m[0] for m in MEMBERS]))
    print('P1_ARTIFACT gradcam_maps.npz ' + base64.b64encode(buffer.getvalue()).decode(), flush=True)
    print('GRADCAM_DONE ' + json.dumps({'images': len(images), 'members': [m[0] for m in MEMBERS], 'ensemble_probability': [round(float(p), 4) for p in ensemble]}), flush=True)


if __name__ == '__main__':
    main()

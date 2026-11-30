"""ONNX (onnxruntime) vs PyTorch member logits on the 64 pool images."""
import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).parent))
import numpy as np, torch, onnxruntime as ort
from deepfake_core_x1 import load_bundle, decode_rgb
from common import BUNDLE, pool_images, normalize_nchw
models, _ = load_bundle(BUNDLE, torch.device('cpu'))
x = normalize_nchw([decode_rgb(p) for p in pool_images()])
for m, n in zip(models, ['convnext_tiny', 'swin_s']):
    s = ort.InferenceSession(f'{n}_s.onnx', providers=['CPUExecutionProvider'])
    with torch.inference_mode(): ref = np.concatenate([m(torch.from_numpy(x[i:i+1])).numpy() for i in range(64)]).ravel()
    got = np.concatenate([s.run(None, {'input': x[i:i+1]})[0] for i in range(64)]).ravel()
    print(f'ONNX vs torch {n}: max|logit diff| = {np.abs(ref-got).max():.3e}', flush=True)

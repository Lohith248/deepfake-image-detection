"""Inference for the four-member ensemble. Usage:
  python inference_script.py --test_dir ./test/images/ --weights ./model_weights.pt --output predictions.csv
The member set is chosen by release_policy.json:
  K4 = ConvNeXt-T + Swin-S + CLIP ViT-L/14 (E1) + DINOv2 ViT-L/14 reg4 (E2);  K3 = E1 + E2;  CTSS = ConvNeXt-T + Swin-S only.  Fusion = plain mean of logits, FP32, threshold 0.5.
CPU fallback requires a measured, hash-bound policy."""
import sys
sys.dont_write_bytecode = True
import argparse
import json
import math
import os
import shutil
from pathlib import Path
import time

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import torch
from torch.utils.data import DataLoader
from deepfake_core_x1 import ImageFolder, load_bundle, predict, sha256, write_predictions
from deepfake_encoders import MEMBERS as ENCODERS, Fp16Autocast, load_encoder

DEFAULT_CONFIGURATION = 'K4'
CONFIGURATIONS = {'K3': ['E1', 'E2'], 'K4': ['CT', 'SS', 'E1', 'E2'], 'CTSS': ['CT', 'SS']}  # K4 (all four members) is the submitted model


def choose_device(requested, cuda_available, policy, bundle_hash):
    if requested == 'cpu':
        return 'cpu'
    if cuda_available:
        return 'cuda'
    if policy.get('cpu_fallback_enabled') is True and policy.get('bundle_sha256') == bundle_hash:
        return 'cpu'
    print('WARNING: CUDA unavailable; running on CPU (about 2.8 s per image, FP32)', file=sys.stderr)
    return 'cpu'


def validate_metadata(models, meta):
    if len(models) != 2 or meta.get('candidate') != 'CT_SS' or meta.get('combination') != 'logit_mean':
        raise ValueError('Expected the frozen two-member CT_SS bundle')
    if [item.get('architecture') for item in meta.get('provenance') or []] != ['convnext_tiny', 'swin_s']:
        raise ValueError('Expected ConvNeXt-T and Swin-S members in that order')
    if meta.get('threshold') != .5 or meta.get('temperature') != 1. or meta.get('precision') != 'fp32':
        raise ValueError('Frozen inference settings changed')


def resolve_configuration(cli_value, policy):
    if cli_value is not None:
        value = cli_value
    elif 'configuration' in policy:
        value = policy['configuration']
    else:
        print(f'No configuration in release_policy.json (or no policy file); using default {DEFAULT_CONFIGURATION}', file=sys.stderr)
        value = DEFAULT_CONFIGURATION
    if value not in CONFIGURATIONS:
        raise ValueError(f'Unknown configuration {value!r}; expected one of {sorted(CONFIGURATIONS)}')
    return value


def resolve_encoder_precision(cli_value, policy, cuda_available=False):
    if cli_value is not None:
        value = cli_value
    elif 'encoder_precision' in policy:
        value = policy['encoder_precision']
    else:
        value = 'fp16' if cuda_available else 'fp32'
        print(f'No encoder_precision in release_policy.json (or no policy file); using default {value}', file=sys.stderr)
    if value not in ('fp32', 'fp16'):
        raise ValueError(f'Unknown encoder_precision {value!r}; expected fp32 or fp16')
    return value


def find_file(name, folders, what):
    for folder in folders:
        if (folder / name).is_file():
            return folder / name
    raise FileNotFoundError(f'Missing {what} {name}; looked in: ' + ', '.join(str(f) for f in folders) + '. Keep the encoders/ folder and release_policy.json together with the weights.')


def load_members(configuration, weights, device, encoder_precision='fp32'):
    """Models in the fixed order of CONFIGURATIONS[configuration]; every file must exist (no silent fallback to a smaller set)."""
    members = CONFIGURATIONS[configuration]; models = []
    meta = {'combination': 'logit_mean', 'temperature': 1., 'threshold': .5}
    if 'CT' in members:
        cnn_models, cnn_meta = load_bundle(weights, device)
        validate_metadata(cnn_models, cnn_meta)
        models += cnn_models; meta = cnn_meta
    for name in members:
        if name in ENCODERS:
            path = find_file(ENCODERS[name]['file'], [weights.parent / 'encoders', Path(__file__).resolve().parent / 'encoders', Path.cwd() / 'encoders'], 'encoder weights')
            enc = load_encoder(path, name, device)[0]
            models.append(Fp16Autocast(enc) if encoder_precision == 'fp16' else enc)
    if len(models) != len(members): raise ValueError('Member count mismatch')
    return models, meta


def decode_workers():
    """Image decoding in worker processes only where it helps and is safe: not on Windows (spawn costs about 8 s, measured slower than decoding in-process) and not when /dev/shm is too small to pass batches (containers)."""
    if os.name == 'nt':
        return 0
    try:
        if shutil.disk_usage('/dev/shm').free < 1 << 30:
            return 0
    except OSError:
        return 0
    return min(4, os.cpu_count() or 1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--test_dir', required=True)
    p.add_argument('--weights', type=Path, required=True)
    p.add_argument('--output', type=Path, default=Path('predictions.csv'))
    p.add_argument('--device', choices=['cuda', 'cpu'], default='cuda')
    p.add_argument('--batch_size', type=int, default=64)
    p.add_argument('--workers', type=int, default=0)
    p.add_argument('--precision', choices=['fp32'], default='fp32')
    p.add_argument('--threshold', type=float, default=.5)
    p.add_argument('--encoder_precision', choices=['fp32', 'fp16'], default=None, help='override release_policy.json (testing only)')
    p.add_argument('--configuration', choices=sorted(CONFIGURATIONS), default=None, help='override release_policy.json (testing only)')
    args = p.parse_args()
    if args.batch_size < 1 or args.workers < 0:
        p.error('Batch size must be positive and workers nonnegative')
    if not math.isfinite(args.threshold) or not 0 <= args.threshold <= 1:
        p.error('Threshold must be finite and in [0,1]')
    if args.batch_size != 64 or args.workers != 0:
        print('Compatibility flags accepted; frozen inference uses batch size 64 (image decoding uses up to 4 worker processes on Linux, none on Windows)', file=sys.stderr)
    if args.threshold != .5:
        print('Compatibility threshold accepted; frozen labels use threshold 0.5', file=sys.stderr)
    if args.output.exists():
        print('Existing output will be replaced atomically only after successful inference; on failure previous CSV remains unchanged', file=sys.stderr)
    started = time.perf_counter()
    policy_path = next((d / 'release_policy.json' for d in (args.weights.parent, Path(__file__).resolve().parent) if (d / 'release_policy.json').is_file()), None)
    policy = json.loads(policy_path.read_text()) if policy_path else {}
    device_name = choose_device(args.device, torch.cuda.is_available(), policy, sha256(args.weights))
    torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    device = torch.device(device_name)
    try:
        dataset = ImageFolder(args.test_dir)
    except ValueError as exc:
        if str(exc) == 'No supported images':
            print(f'ERROR: no supported images (.jpg .jpeg .png .bmp .webp .tif .tiff) in {args.test_dir}', file=sys.stderr)
            sys.exit(2)
        raise
    kept = set(dataset.paths)
    ignored = sum(1 for item in Path(args.test_dir).iterdir() if item not in kept)
    if ignored:
        print(f'Ignored {ignored} sidecars/subdirectories; flat-directory inference only', file=sys.stderr)
    configuration = resolve_configuration(args.configuration, policy)
    encoder_precision = resolve_encoder_precision(args.encoder_precision, policy, device.type == 'cuda')
    models, meta = load_members(configuration, args.weights, device, encoder_precision)
    loader = DataLoader(dataset, batch_size=64, num_workers=decode_workers(), persistent_workers=False, shuffle=False)
    failed = set()
    ids, probabilities = predict(models, loader, device, meta, 'fp32', failed)
    if ids != [item.stem for item in dataset.paths]:
        raise ValueError('Incomplete or reordered output IDs')
    if device.type == 'cuda':
        torch.cuda.synchronize()
    print(json.dumps({'rows': len(ids), 'device': str(device), 'precision': 'fp32', 'encoder_precision': encoder_precision if device.type == 'cuda' else 'fp32', 'configuration': configuration,
                      'inside_process_seconds': time.perf_counter() - started,
                      'status': 'inference complete; committing output'}))
    if failed:
        probabilities = [.5 if i in failed else q for i, q in zip(ids, probabilities)]
        print(f'WARNING: {len(failed)} undecodable image(s) scored 0.5: {sorted(failed)[:5]}', file=sys.stderr)
    write_predictions(args.output, ids, probabilities, .5)


if __name__ == '__main__':
    main()

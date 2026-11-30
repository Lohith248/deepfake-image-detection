#!/usr/bin/env python3
"""Lay out the work folder that scripts/train_final_v3.py expects (stdlib only).

Run it from the unpacked source-code folder (the folder that holds scripts/, experiments/,
full_manifest.csv and pool_manifest.csv):

    python scripts/make_training_folder.py --train-dir <organiser training folder> [--pool-only] [--relax-environment-checks]

<organiser training folder> is the folder that contains the two sub-folders `real/` and `fake/`
with the 7,000 training images, one `<image_id>.jpg` per image.

What it does
  1. checks the SHA-256 of full_manifest.csv and pool_manifest.csv against experiments/final_protocol_v3.json
  2. copies every image listed in full_manifest.csv to pool-images/ or holdout-images/ (the paths in the manifest)
     after checking its SHA-256 against the manifest; --pool-only copies only the 5,950 pool images
     (enough for `train_final_v3.py --dry-run`)
  3. with --relax-environment-checks, rewrites three checks in this folder's copy of scripts/train_p1.py and
     scripts/train_final_v3.py that otherwise stop the launcher on any machine other than our training machine
     (exact GPU identity, Python 3.10.22 + torch 2.7.1+cu128, GPU name). Nothing else is changed.
  4. writes source-hashes.json (SHA-256 of every .py/.json/.sh/.txt file of this folder), which the launcher verifies.
     It is written last, so it describes the files as they are after step 3.
"""
import argparse, csv, hashlib, json, shutil, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


PATCHES = {
    'scripts/train_p1.py': [(
        "if uuid!='GPU-4f7dd3a1-55b5-1d57-d0ad-00186da5363e' or (check_free and float(free)<10000):raise RuntimeError('Primary GPU unavailable')",
        "if check_free and float(free)<10000:raise RuntimeError('Less than 10 GB of GPU memory free')")],
    'scripts/train_final_v3.py': [(
        "    if not expected:\n        raise RuntimeError('Pinned remote environment required')",
        "    if not expected:\n        print('WARNING: not the pinned environment (Python 3.10.22, torch 2.7.1+cu128); continuing', file=sys.stderr)"), (
        "    if not torch.cuda.is_available() or '5060 Ti' not in torch.cuda.get_device_name(0):\n        raise RuntimeError('Verified primary GPU required')",
        "    if not torch.cuda.is_available():\n        raise RuntimeError('A CUDA GPU is required')")],
}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--train-dir', type=Path, required=True)
    ap.add_argument('--pool-only', action='store_true')
    ap.add_argument('--relax-environment-checks', action='store_true')
    a = ap.parse_args()
    protocol = json.loads((ROOT / 'experiments/final_protocol_v3.json').read_text(encoding='utf-8'))
    pins = protocol['manifest_hashes']
    for name, key in (('full_manifest.csv', 'full'), ('pool_manifest.csv', 'pool'), ('splits/train_manifest.csv', 'frozen_split')):
        got = sha256(ROOT / name)
        if got != pins[key]:
            sys.exit(f'{name}: SHA-256 {got} differs from the pinned {pins[key]}')
    print('manifests match the hashes pinned in experiments/final_protocol_v3.json')
    with open(ROOT / 'full_manifest.csv', newline='', encoding='utf-8') as f:
        rows = list(csv.DictReader(f))
    copied = skipped = 0
    for r in rows:
        if a.pool_only and r['partition'] != 'pool':
            continue
        src = a.train_dir / ('fake' if r['label'] == '1' else 'real') / (r['image_id'] + '.jpg')
        dst = ROOT / r['relative_path']
        if not src.is_file():
            sys.exit(f'missing image: {src}')
        if sha256(src) != r['sha256']:
            sys.exit(f'SHA-256 differs from the manifest: {src}')
        if dst.is_file() and sha256(dst) == r['sha256']:
            skipped += 1
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dst)
        copied += 1
    print(f'images: {copied} copied, {skipped} already in place')
    if a.relax_environment_checks:
        for name, pairs in PATCHES.items():
            text = (ROOT / name).read_text(encoding='utf-8')
            for old, new in pairs:
                if new in text:
                    continue
                if text.count(old) != 1:
                    sys.exit(f'{name}: expected text not found exactly once; is this the original file?')
                text = text.replace(old, new)
            (ROOT / name).write_text(text, encoding='utf-8', newline='')
        print('environment checks relaxed in scripts/train_p1.py and scripts/train_final_v3.py')
    hashes = {}
    for p in sorted(ROOT.rglob('*')):
        rel = p.relative_to(ROOT).as_posix()
        if p.is_file() and p.suffix in ('.py', '.json', '.sh', '.txt') and rel != 'source-hashes.json' and '__pycache__' not in p.parts \
                and not rel.startswith(('pool-images/', 'holdout-images/', 'final-results/')):
            hashes[rel] = sha256(p)
    (ROOT / 'source-hashes.json').write_text(json.dumps(hashes, indent=1) + '\n', encoding='utf-8')
    print(f'source-hashes.json written ({len(hashes)} files)')


if __name__ == '__main__':
    main()

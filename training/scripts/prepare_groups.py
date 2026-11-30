"""Read-only TRAIN source-group screen and deterministic immutable split freeze.

scan -> review candidate sheets -> record review.csv -> freeze.
No test paths, external models or training. Existing broad audit edges are kept
as conservative leakage groups; new candidates require a recorded review.
"""
import argparse
import csv
import hashlib
import importlib.util
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageOps

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'runs/g0'


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def dump_csv(path, rows, fields):
    with path.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(rows)


def helpers():
    spec = importlib.util.spec_from_file_location('audit_helpers', ROOT / 'planning-evidence/audit_train.py')
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m


def train_rows():
    with (ROOT / 'planning-evidence/train-audit-images.csv').open(newline='', encoding='utf-8') as f:
        rows = list(csv.DictReader(f))
    return sorted(rows, key=lambda r: r['image_id'])


def scan():
    if (ROOT / 'splits/freeze.json').exists():
        raise RuntimeError('Splits are frozen; do not overwrite their candidate inputs. Create a new version for a new audit.')
    OUT.mkdir(parents=True, exist_ok=True)
    h = helpers(); rows = train_rows(); by_id = {r['image_id']: r for r in rows}
    prior = json.loads((ROOT / 'planning-evidence/train-audit-pairs.json').read_text())['candidate_pairs']
    old = {tuple(sorted((r['id_a'], r['id_b']))) for r in prior}
    candidates = defaultdict(set)
    for a, b, *_ in json.loads((ROOT / 'planning-evidence/transform-audit-20261031/new_pairs.json').read_text()):
        candidates[tuple(sorted((a, b)))].add('transform_probe')
    for r in json.loads((ROOT / 'planning-evidence/review-resolution-20261031/mirror-candidates.json').read_text()):
        candidates[tuple(sorted((r['id_a'], r['id_b'])))].add('review_mirror_probe')
    originals, mirrors, border, border_mirror, thumbs = [], [], [], [], {}
    mtimes = {}
    for r in rows:
        path = ROOT / r['relative_path']; mtimes[str(path)] = path.stat().st_mtime_ns
        if digest(path) != r['file_sha256']:
            raise ValueError('Training content changed: ' + r['image_id'])
        with Image.open(path) as im:
            im = im.convert('RGB'); flip = ImageOps.mirror(im)
            originals.append(h.hashes(im)); mirrors.append(h.hashes(flip))
            def ring(x):
                # Four 32px boundary strips arranged into one descriptor image.
                strips = [x.crop((0, 0, 224, 32)), x.crop((0, 192, 224, 224)),
                          x.crop((0, 32, 32, 192)), x.crop((192, 32, 224, 192))]
                y = Image.new('RGB', (32, 32))
                for j, strip in enumerate(strips): y.paste(strip.resize((32, 8)), (0, j * 8))
                return h.hashes(y), float(np.asarray(y.convert('L')).std())
            border.append(ring(im)); border_mirror.append(ring(flip))
            thumbs[r['image_id']] = np.asarray(im.convert('L').resize((64, 64)), dtype=np.float32) / 255
    for name, left, right, radius, dhmax in [
        ('mirror_full', originals, mirrors, 8, 16),
        ('border_original', [x[0] for x in border], [x[0] for x in border], 6, 10),
        ('border_mirror', [x[0] for x in border], [x[0] for x in border_mirror], 6, 10)]:
        tree = h.BKTree()
        for i, value in enumerate(left): tree.insert(value[0], i)
        found = 0
        for j, value in enumerate(right):
            for i, _ in tree.query(value[0], radius):
                if i == j or (left[i][1] ^ value[1]).bit_count() > dhmax: continue
                if name.startswith('border') and (border[i][1] < 8 or border[j][1] < 8): continue
                key = tuple(sorted((rows[i]['image_id'], rows[j]['image_id'])))
                if key not in old:
                    candidates[key].add(name); found += 1
        print(name, 'directed hits', found, flush=True)
    result = []
    for n, ((a, b), methods) in enumerate(sorted(candidates.items())):
        if (a, b) in old: continue
        x, y = thumbs[a], thumbs[b]
        original = h.ssim(x, y); mirrored = h.ssim(x, y[:, ::-1])
        result.append({'candidate_id': f'g0-{n:04d}', 'id_a': a, 'id_b': b,
                       'methods': '|'.join(sorted(methods)), 'original_ssim': original, 'mirror_ssim': mirrored,
                       'recommended_view': 'mirror' if mirrored > original else 'original'})
    dump_csv(OUT / 'candidates.csv', result, list(result[0]))
    for page_start in range(0, len(result), 20):
        sheet = Image.new('RGB', (4 * 320, 5 * 190), 'white'); draw = ImageDraw.Draw(sheet)
        for k, r in enumerate(result[page_start:page_start + 20]):
            x, y = (k % 4) * 320, (k // 4) * 190
            for side in ['a', 'b']:
                with Image.open(ROOT / by_id[r['id_' + side]]['relative_path']) as im:
                    im = im.convert('RGB')
                    if side == 'b' and r['recommended_view'] == 'mirror': im = ImageOps.mirror(im)
                    sheet.paste(im.resize((156, 156)), (x + (160 if side == 'b' else 0), y))
            draw.text((x, y + 157), r['candidate_id'] + ' B:' + r['recommended_view'], fill='black')
            draw.text((x, y + 172), r['id_a'][:8] + ' / ' + r['id_b'][:8], fill='black')
        sheet.save(OUT / f'candidates-{page_start // 20:02d}.jpg', quality=92)
    changed = [p for p, stamp in mtimes.items() if Path(p).stat().st_mtime_ns != stamp]
    assert not changed, changed
    (OUT / 'scan.json').write_text(json.dumps({'train_count': len(rows), 'prior_edges': len(old), 'new_candidates': len(result),
        'train_files_hash_verified': True, 'train_mtimes_changed': changed, 'external_feature_pass': 'not_run',
        'limitations': 'Candidate similarity is not identity/source proof. No labels printed on contact sheets.'}, indent=2))
    print('Review candidates:', len(result), flush=True)


def freeze():
    rows = train_rows(); ids = [r['image_id'] for r in rows]; index = {v: i for i, v in enumerate(ids)}
    with (OUT / 'candidates.csv').open(newline='') as f: candidates = {r['candidate_id']: r for r in csv.DictReader(f)}
    with (OUT / 'review.csv').open(newline='') as f: review = list(csv.DictReader(f))
    assert {r['candidate_id'] for r in review} == set(candidates), 'Every new candidate requires review'
    assert len(review) == len(candidates), 'Duplicate candidate review'
    prior = json.loads((ROOT / 'planning-evidence/train-audit-pairs.json').read_text())['candidate_pairs']
    edges = [(r['id_a'], r['id_b']) for r in prior]
    for r in review:
        assert r['decision'] in ['group', 'conservative_group', 'reject'], r
        assert r['reason'].strip(), r
        if r['decision'] != 'reject':
            c = candidates[r['candidate_id']]; edges.append((c['id_a'], c['id_b']))
    parent = {i: i for i in ids}
    def find(i):
        while parent[i] != i: parent[i] = parent[parent[i]]; i = parent[i]
        return i
    for a, b in edges: parent[find(b)] = find(a)
    groups = defaultdict(list)
    for i in ids: groups[find(i)].append(i)
    group_id = {}
    for values in groups.values():
        gid = 'g-' + hashlib.sha256('|'.join(sorted(values)).encode()).hexdigest()[:16]
        for i in values: group_id[i] = gid
    y = np.array([int(r['label']) for r in rows]); g = np.array([group_id[i] for i in ids])
    # Allocate by label counts only; never retry based on model performance.
    # One 15% holdout and five 17% bins give five folds over the 85% pool.
    rng = random.Random(20261031)
    components = list(groups.values()); rng.shuffle(components)
    components.sort(key=len, reverse=True)
    targets = np.array([.15] + [.17] * 5)[:, None] * np.bincount(y, minlength=2)[None, :]
    counts = np.zeros((6, 2), dtype=float); allocation = {}
    for values in components:
        vector = np.bincount([y[index[i]] for i in values], minlength=2)
        delta = (((counts + vector - targets) ** 2 - (counts - targets) ** 2) / targets).sum(axis=1)
        chosen = int(np.argmin(delta)); counts[chosen] += vector
        for i in values: allocation[i] = chosen
    bins = np.array([allocation[i] for i in ids]); holdout = bins == 0; fold = bins - 1
    manifest = [{'image_id': i, 'label': int(y[j]), 'relative_path': rows[j]['relative_path'], 'group_id': group_id[i],
                 'partition': 'holdout' if holdout[j] else 'pool', 'fold': int(fold[j])} for j, i in enumerate(ids)]
    for values in groups.values():
        positions = [index[i] for i in values]
        assert len({(bool(holdout[j]), int(fold[j])) for j in positions}) == 1, values
    stats = {}
    for part, mask in [('holdout', holdout)] + [(f'fold{k}', fold == k) for k in range(5)]:
        stats[part] = {'images': int(mask.sum()), 'real': int((y[mask] == 0).sum()), 'fake': int(y[mask].sum()), 'fake_fraction': float(y[mask].mean())}
        assert abs(stats[part]['fake_fraction'] - float(y.mean())) <= .02, stats[part]
    target = ROOT / 'splits'; target.mkdir(exist_ok=True)
    content = {'seed': 20261031, 'method': 'Deterministic largest-group-first allocation minimizing class-count target error; targets15%,17%,17%,17%,17%,17%', 'metadata_sha256': digest(ROOT / 'hackathon_dataset/train_metadata.csv'),
               'review_sha256': digest(OUT / 'review.csv'), 'candidate_sha256': digest(OUT / 'candidates.csv'),
               'audit_pairs_sha256': digest(ROOT / 'planning-evidence/train-audit-pairs.json'),
               'group_count': len(groups), 'non_singleton_groups': sum(len(v)>1 for v in groups.values()),
               'max_group_size': max(map(len, groups.values())), 'stats': stats,
               'limitations': 'Common-source similarity groups only; identity/generator disjointness not certified. No pretrained feature pass.'}
    # Freeze is immutable: identical reruns verify, changed content cannot overwrite.
    import io
    stream = io.StringIO(newline=''); w = csv.DictWriter(stream, fieldnames=list(manifest[0])); w.writeheader(); w.writerows(manifest)
    encoded = stream.getvalue().encode('utf-8'); content['manifest_sha256'] = hashlib.sha256(encoded).hexdigest()
    freeze_bytes = (json.dumps(content, indent=2, sort_keys=True) + '\n').encode()
    for path, data in [(target/'train_manifest.csv', encoded), (target/'freeze.json', freeze_bytes)]:
        if path.exists(): assert path.read_bytes() == data, f'Frozen artifact differs: {path}; create a new version explicitly'
        else: path.write_bytes(data)
    print(json.dumps(content, indent=2), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('phase', choices=['scan', 'freeze']); args = p.parse_args()
    scan() if args.phase == 'scan' else freeze()

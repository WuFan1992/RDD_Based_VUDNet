"""Paired A/B descriptor mechanism evaluation. Run with python -m benchmarks.compare_descriptors."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from benchmarks.descriptor_ranking import ranking_values, summarize


def digest(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def pair_seed(seed, key):
    return (int(hashlib.sha256(key.encode()).hexdigest()[:16], 16)+seed) % (2**63-1)


def resolve_npz_paths(paths):
    """Expand directories deterministically and reject invalid inputs before model loading."""
    result, seen = [], set()
    for path in paths:
        path = Path(path)
        candidates = sorted(path.glob('*.npz')) if path.is_dir() else [path]
        if not candidates:
            raise ValueError(f'No .npz files found in directory: {path}')
        for candidate in candidates:
            if not candidate.is_file() or candidate.suffix.lower() != '.npz':
                raise ValueError(f'Expected an existing .npz file or directory containing .npz files: {candidate}')
            key = candidate.resolve()
            if key not in seen:
                seen.add(key)
                result.append(candidate)
    return result


@torch.no_grad()
def gt_candidates(batch, stride):
    # Same depth warp and mutual reprojection test as training.spvs_coarse.
    # Explicit bounds and deduplication also handle rectangular, unequal image sizes.
    from src.dataset.utils import warp, EmptyTensorError
    params = [{k: v[0] for k, v in batch[name].items()}
              for name in ('warp01_params', 'warp10_params')]
    h0, w0 = batch['image0'].shape[-2:]
    h1, w1 = batch['image1'].shape[-2:]
    device = batch['image0'].device
    y, x = torch.meshgrid(torch.arange(h1//stride, device=device),
                          torch.arange(w1//stride, device=device), indexing='ij')
    points = torch.stack((x.flatten(), y.flatten()), -1).float()*stride
    try:
        source_valid, projected, _, _ = warp(points, params[1])
        projected_valid, back, ids, _ = warp(projected, params[0])
    except EmptyTensorError:
        return points.new_empty((0, 4))
    good = torch.linalg.vector_norm(source_valid[ids]-back, dim=-1) < 1.5
    gt = torch.cat((projected_valid[good], back[good]), -1)/stride
    bins = gt.long()
    keep = torch.isfinite(gt).all(-1) & (gt >= 0).all(-1)
    keep &= (bins[:,0] < w0//stride) & (bins[:,1] < h0//stride)
    keep &= (bins[:,2] < w1//stride) & (bins[:,3] < h1//stride)
    gt = gt[keep].cpu()
    # Stable one-to-one feature-cell GT, independent of either model.
    seen0, seen1, selected = set(), set(), []
    for i, row in enumerate(gt.long().tolist()):
        a, b = tuple(row[:2]), tuple(row[2:])
        if a not in seen0 and b not in seen1:
            selected.append(i)
            seen0.add(a)
            seen1.add(b)
    return gt[selected].to(device)


def batch_to_device(batch, device):
    return {k: batch_to_device(v, device) if isinstance(v, dict)
            else v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--weights-a', required=True, type=Path)
    p.add_argument('--weights-b', required=True, type=Path)
    p.add_argument('--config-a', type=Path)
    p.add_argument('--config-b', type=Path)
    p.add_argument('--data-root', required=True, type=Path, help='MegaDepth_v1 root with RGB images AND depth maps')
    p.add_argument('--indices', required=True, type=Path, nargs='+', help='Scene-info NPZ files or directories (all immediate *.npz files), with image/depth paths, pair_infos, intrinsics and poses')
    p.add_argument('--pairs-from', type=Path, nargs='+', help='Optional mega_1500 NPZ files: restrict geometry indices to these exact directed image pairs')
    p.add_argument('--output', required=True, type=Path, help='New directory; existing directories are never overwritten')
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--image-size', type=int, default=1600)
    p.add_argument('--max-points', type=int, default=4096)
    p.add_argument('--min-points', type=int, default=30)
    p.add_argument('--block-size', type=int, default=512)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--cap', type=float, default=.85)
    p.add_argument('--max-pairs', type=int, help='Optional smoke-test limit, across all supplied index files')
    p.add_argument('--save-point-values', action='store_true')
    args = p.parse_args()
    if not 2 <= args.min_points <= args.max_points or args.image_size < 32 or args.block_size < 1:
        p.error('Need 2 <= min-points <= max-points, image-size >= 32 and block-size >= 1')
    if not -1 <= args.cap <= 1 or (args.max_pairs is not None and args.max_pairs < 1):
        p.error('Invalid cap or max-pairs')
    try:
        args.indices = resolve_npz_paths(args.indices)
        if args.pairs_from:
            args.pairs_from = resolve_npz_paths(args.pairs_from)
    except ValueError as exc:
        p.error(str(exc))
    if args.output.exists():
        p.error(f'Output already exists: {args.output}. Choose a NEW directory; existing results are never overwritten.')
    return args


@torch.inference_mode()
def main():
    args = parse_args()
    # Lazy imports let --help and metric unit tests run without the training stack.
    from src.PosA import build
    from src.dataset.megadepth import MegaDepthDataset, fix_path_from_d2net
    from torch.utils.data._utils.collate import default_collate
    torch.manual_seed(args.seed)
    np.random.seed(args.seed % (2**32))
    if args.device.startswith('cuda'):
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cuda.matmul.allow_tf32 = False
    models = [build(config=str(c) if c else None, weights=str(w)).to(args.device)
              for c, w in [(args.config_a, args.weights_a), (args.config_b, args.weights_b)]]
    for model in models:
        model.eval()
    if models[0].stride != models[1].stride:
        raise ValueError('A/B descriptor strides differ; shared feature-grid comparison is undefined')
    stride = models[0].stride
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output/'gt').mkdir()
    if args.save_point_values:
        (args.output/'point_values').mkdir()
    manifest = {k: [str(x) for x in v] if isinstance(v, list) else str(v) if isinstance(v, Path) else v
                for k, v in vars(args).items()}
    manifest.update(stride=stride, torch_version=torch.__version__,
                    weights_a_sha256=digest(args.weights_a), weights_b_sha256=digest(args.weights_b),
                    indices_sha256={str(p): digest(p) for p in args.indices},
                    protocol='depth GT feature-cell candidates; no detector, capping, or DS threshold at evaluation')
    (args.output/'manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    requested = None
    if args.pairs_from:
        requested = set()
        for path in args.pairs_from:
            data = np.load(path, allow_pickle=True)
            try:
                for pair in data['pair_infos']:
                    a, b = pair[0]
                    requested.add('|'.join(fix_path_from_d2net(str(data['image_paths'][j])) for j in (a,b)))
            finally:
                if hasattr(data, 'close'):
                    data.close()
        if not requested:
            raise ValueError('No image pairs in --pairs-from')
    pools = {'A': {}, 'B': {}}
    rows, skipped, seen = [], [], set()
    attempted = 0
    for index_path in args.indices:
        dataset = MegaDepthDataset(str(args.data_root), str(index_path), num_per_scene=-1,
                                   image_size=args.image_size, min_overlap_score=-float('inf'),
                                   max_overlap_score=float('inf'), gray=False, train=False)
        for i in range(len(dataset)):
            if args.max_pairs and attempted >= args.max_pairs:
                break
            a, b = dataset.pair_infos[i][0]
            key = '|'.join(str(dataset.scene_info['image_paths'][j]) for j in (a,b))
            if requested is not None and key not in requested:
                continue
            item = dataset[i]
            if key in seen:
                continue
            seen.add(key)
            attempted += 1
            batch = batch_to_device(default_collate([item]), args.device)
            gt = gt_candidates(batch, stride)
            original_count = len(gt)
            if len(gt) < args.min_points:
                skipped.append(dict(pair=key, index=str(index_path), gt_count=len(gt),
                                    reason='insufficient_valid_depth_correspondences'))
                continue
            generator = torch.Generator().manual_seed(pair_seed(args.seed, key))
            selection = torch.randperm(len(gt), generator=generator)[:args.max_points]
            gt = gt[selection.to(gt.device)]
            token = hashlib.sha256(key.encode()).hexdigest()[:20]
            np.savez_compressed(args.output/'gt'/f'{token}.npz',
                                gt_feature_coords=gt.cpu().numpy(), selection=selection.numpy(),
                                pair_names=np.asarray(item['pair_names']), stride=stride)
            record = dict(pair_id=token, image0=item['pair_names'][0], image1=item['pair_names'][1],
                          index=str(index_path), index_pair=i, original_gt_count=original_count, num_points=len(gt))
            per_model = {}
            for label, model in zip(('A', 'B'), models):
                feats = []
                for image, coords in [('image0', gt[:,:2]), ('image1', gt[:,2:])]:
                    feature, _ = model.descriptor(batch[image])
                    xy = coords.long()
                    if (xy[:,0] >= feature.shape[-1]).any() or (xy[:,1] >= feature.shape[-2]).any():
                        raise ValueError('GT point outside descriptor feature grid')
                    feats.append(feature[0,:,xy[:,1],xy[:,0]].T)
                values = ranking_values(*feats, cap=args.cap, block_size=args.block_size)
                per_model[label] = values
                stats = summarize(values)
                for name, value in stats.items():
                    if isinstance(value, dict):
                        for sub, val in value.items():
                            record[f'{label}_{name}_{sub}'] = val
                    elif name != 'num_points':
                        record[f'{label}_{name}'] = value
                for name, v in values.items():
                    pools[label].setdefault(name, []).append(v)
                if args.save_point_values:
                    np.savez_compressed(args.output/'point_values'/f'{token}_{label}.npz',
                                        **{k: v.numpy() for k,v in values.items()})
            for name in per_model['A']:
                record[f'delta_{name}_mean'] = (per_model['B'][name]-per_model['A'][name]).mean().item()
            rows.append(record)
            print(f'{attempted}: {token} N={len(gt)} gap A={record["A_gap_min_mean"]:.4f} B={record["B_gap_min_mean"]:.4f}', flush=True)
    missing = sorted(requested-seen) if requested is not None else []
    (args.output/'missing_pairs.json').write_text(json.dumps(missing, indent=2), encoding='utf-8')
    if missing and not args.max_pairs:
        raise RuntimeError(f'{len(missing)} requested pairs absent from geometry indices; see missing_pairs.json. Supply matching scene_info indices.')
    (args.output/'skipped_pairs.json').write_text(json.dumps(skipped, indent=2), encoding='utf-8')
    if not rows:
        raise RuntimeError('No evaluable pairs. Check RGB/depth paths, calibration and GT visibility; see skipped_pairs.json')
    with (args.output/'pairs.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    pooled = {label: {k: torch.cat(v) for k,v in pool.items()} for label,pool in pools.items()}
    summary = dict(attempted_pairs=attempted, evaluated_pairs=len(rows), skipped_pairs=len(skipped),
                   point_weighted={label: summarize(v) for label,v in pooled.items()},
                   pair_weighted_mean={label: {k: float(np.mean([r[k] for r in rows]))
                                              for k in rows[0] if k.startswith(label+'_') and k.endswith('_mean')}
                                       for label in ('A','B')},
                   paired_point_deltas_b_minus_a={k: {'mean': (pooled['B'][k]-pooled['A'][k]).mean().item(),
                       'p10': torch.quantile(pooled['B'][k]-pooled['A'][k], .1).item(),
                       'p50': torch.quantile(pooled['B'][k]-pooled['A'][k], .5).item(),
                       'p90': torch.quantile(pooled['B'][k]-pooled['A'][k], .9).item()}
                       for k in pooled['A']})
    (args.output/'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False), encoding='utf-8')
    print('Saved paired descriptor evaluation to', args.output)


if __name__ == '__main__':
    main()

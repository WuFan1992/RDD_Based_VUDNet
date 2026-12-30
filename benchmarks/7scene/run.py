"""Localize Fire queries using NetVLAD, local features, COLMAP 2D–3D and PnP."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from tqdm import tqdm

from benchmarks.mega1500forall.extractors import METHODS, THIRD, PairMatcher, build_extractor, defaults, require
from .data import associate, camera_matrix, images_for, map_observations, pose_for, reference_alignment, rotation_error


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def summary(rows):
    valid = [r for r in rows if r['status'] != 'invalid_ground_truth']
    success = [r for r in valid if r['status'] == 'ok']
    def recall(metres, degrees):
        return (100 * sum(r['translation_error_m'] < metres and r['rotation_error_deg'] < degrees for r in success) / len(valid)) if valid else None
    return {'queries': len(rows), 'valid_ground_truth': len(valid), 'invalid_ground_truth': len(rows) - len(valid),
            'localized': len(success), 'failure_rate_percent': 100 * (len(valid) - len(success)) / len(valid) if valid else None,
            'median_translation_error_m_success_only': float(np.median([r['translation_error_m'] for r in success])) if success else None,
            'median_rotation_error_deg_success_only': float(np.median([r['rotation_error_deg'] for r in success])) if success else None,
            'recall_5cm_5deg_percent': recall(0.05, 5), 'recall_10cm_5deg_percent': recall(0.10, 5),
            'recall_25cm_5deg_percent': recall(0.25, 5)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset-root', type=Path, default=Path('datasets/fire'))
    p.add_argument('--retrieval', type=Path, required=True)
    p.add_argument('--model', choices=METHODS, required=True)
    p.add_argument('--weights', type=Path)
    p.add_argument('--descriptor-weights', type=Path, default=THIRD / 'weights/dedode/dedode_descriptor_B.pth')
    p.add_argument('--config', type=Path)
    p.add_argument('--output-dir', type=Path, required=True)
    p.add_argument('--device', default='cuda')
    p.add_argument('--resize', type=int, default=640)
    p.add_argument('--max-keypoints', type=int, default=4096)
    p.add_argument('--matcher', choices=('dual-softmax', 'mnn'), default='dual-softmax')
    p.add_argument('--matching-threshold', type=float, default=0.01)
    p.add_argument('--inverse-temperature', type=float, default=20.)
    p.add_argument('--mnn-threshold', type=float, default=0.)
    p.add_argument('--association-radius', type=float, default=2., help='Reference-to-COLMAP observation distance in original pixels.')
    p.add_argument('--pnp-threshold', type=float, default=4., help='PnP RANSAC reprojection threshold in original pixels.')
    p.add_argument('--pnp-iterations', type=int, default=10000)
    p.add_argument('--pnp-confidence', type=float, default=0.999)
    p.add_argument('--eval-seed', type=int, default=0)
    p.add_argument('--max-queries', type=int, help='Smoke test: process only the first N query images.')
    args = p.parse_args()
    if args.output_dir.exists():
        p.error('Output directory already exists; choose a new directory.')
    if args.resize < 32 or args.max_keypoints < 1 or args.association_radius <= 0 or args.pnp_threshold <= 0 or args.pnp_iterations < 1 or not 0 < args.pnp_confidence < 1:
        p.error('Invalid resize, keypoint count, association radius or PnP settings.')
    if args.max_queries is not None and args.max_queries < 1:
        p.error('--max-queries must be positive.')
    if not 0 <= args.matching_threshold <= 1 or args.inverse_temperature <= 0 or not -1 <= args.mnn_threshold <= 1:
        p.error('Invalid matcher parameters.')
    if args.config and args.model not in ('ours', 'posa'):
        p.error('--config is only used for the user model.')
    device = torch.device(args.device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA is unavailable.')
    try:
        import pycolmap
    except ImportError as exc:
        raise ImportError('Install pycolmap to read the COLMAP sparse model.') from exc
    refs = images_for(args.dataset_root, 1)
    queries = images_for(args.dataset_root, 3) + images_for(args.dataset_root, 4)
    query_by_key = {f'{x.parent.name}/{x.name}': x for x in queries}
    ref_by_key = {f'{x.parent.name}/{x.name}': x for x in refs}
    with np.load(args.retrieval, allow_pickle=False) as data:
        qkeys = data['query'].tolist(); rkeys = data['reference'].tolist(); similarities = data['similarity'].tolist()
        retrieval_metadata = json.loads(str(data['metadata']))
    if len(qkeys) != len(rkeys) or len(qkeys) != len(similarities) or len(set(qkeys)) != len(qkeys):
        raise ValueError('Retrieval file is malformed or contains duplicate queries.')
    if any(q not in query_by_key for q in qkeys) or any(r not in ref_by_key for r in rkeys):
        raise ValueError('Retrieval contains a missing or disallowed query/reference image.')
    if not retrieval_metadata.get('limited_run') and set(qkeys) != set(query_by_key):
        raise ValueError('Full retrieval file does not cover every query image.')
    reconstruction = pycolmap.Reconstruction(str(args.dataset_root / 'sparse'))
    K, dimensions = camera_matrix(reconstruction)
    scale, rotation, translation, alignment = reference_alignment(reconstruction, refs)
    print('Reference-only coordinate alignment:', json.dumps(alignment, indent=2), flush=True)
    if alignment['center_residual_m_p95'] > 0.1 or alignment['orientation_residual_deg_p95'] > 5:
        raise ValueError('Reference model and GT coordinates do not align sufficiently; inspect alignment diagnostics.')
    map_images = {im.name.replace('\\', '/'): im for im in reconstruction.images.values() if im.name.replace('\\', '/').startswith('seq-01/')}
    xyz = {int(pid): np.asarray(point.xyz).copy() for pid, point in reconstruction.points3D.items()}
    weights = require(args.weights or defaults(args.model), f'{args.model} checkpoint')
    config = require(args.config, 'model config') if args.config else None
    extra = []
    if args.model == 'dedodev2':
        extra.append(require(args.descriptor_weights, 'DeDoDe descriptor checkpoint'))
    if args.model == 'traqpoint':
        extra.append(require(THIRD / 'traqpoint_official/third_party/dinov3_convnext_base_pretrain_lvd1689m-801f2ba9.pth', 'DINOv3 checkpoint'))
    extractor = build_extractor(args.model, weights, args.descriptor_weights, config, device, args.max_keypoints)
    matcher = PairMatcher(args.model, extractor, device, args.resize, args.matcher, args.matching_threshold, args.inverse_temperature, args.mnn_threshold)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    metadata = {'model': args.model, 'weights': str(weights), 'weights_sha256': sha256(weights),
                'extra_weights_sha256': {str(x): sha256(x) for x in extra},
                'config': str(config) if config else None, 'config_sha256': sha256(config) if config else None,
                'retrieval_file': str(args.retrieval), 'retrieval_sha256': sha256(args.retrieval), 'retrieval': retrieval_metadata,
                'sparse_model_sha256': {x: sha256(args.dataset_root / 'sparse' / x) for x in ('cameras.bin', 'images.bin', 'points3D.bin')},
                'camera_K': K.tolist(), 'camera_size': list(dimensions), 'alignment': alignment,
                'arguments': {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                'protocol': 'top-1 seq-01 NetVLAD; nearest COLMAP reference observation; PnP RANSAC; reference-only Sim3 alignment',
                'limited_run': bool(retrieval_metadata.get('limited_run') or args.max_queries is not None)}
    (args.output_dir / 'manifest.json').write_text(json.dumps(metadata, indent=2, allow_nan=False), encoding='utf-8')
    rows = []
    cache = {}
    for qkey, rkey, sim in tqdm(list(zip(qkeys, rkeys, similarities))[:args.max_queries], desc=args.model):
        row = {'query': qkey, 'reference': rkey, 'retrieval_similarity': float(sim), 'status': None,
               'matches': 0, 'correspondences_2d3d': 0, 'pnp_inliers': 0, 'pnp_inlier_ratio': None,
               'rotation_error_deg': None, 'translation_error_m': None,
               'estimated_camera_to_world': None}
        gt = pose_for(query_by_key[qkey])
        if gt is None:
            row['status'] = 'invalid_ground_truth'
        elif rkey not in map_images:
            row['status'] = 'reference_not_registered'
        else:
            query_img = cv2.imread(str(query_by_key[qkey]), cv2.IMREAD_COLOR)
            ref_img = cv2.imread(str(ref_by_key[rkey]), cv2.IMREAD_COLOR)
            if query_img is None or ref_img is None:
                row['status'] = 'image_read_failed'
            elif (query_img.shape[1], query_img.shape[0]) != dimensions or (ref_img.shape[1], ref_img.shape[0]) != dimensions:
                raise ValueError(f'Image size does not match COLMAP calibration: {qkey}, {rkey}')
            else:
                qxy, rxy, score = matcher.match(query_img, ref_img)
                row['matches'] = len(qxy)
                if rkey not in cache:
                    cache[rkey] = map_observations(map_images[rkey], reconstruction)
                mxy, mids = cache[rkey]
                xy, points = associate(qxy, rxy, score, mxy, mids, xyz, args.association_radius)
                row['correspondences_2d3d'] = len(xy)
                if len(xy) < 4:
                    row['status'] = 'insufficient_2d3d'
                else:
                    cv2.setRNGSeed(args.eval_seed)
                    try:
                        ok, rv, tv, inliers = cv2.solvePnPRansac(points, xy, K, None, iterationsCount=args.pnp_iterations,
                            reprojectionError=args.pnp_threshold, confidence=args.pnp_confidence, flags=cv2.SOLVEPNP_EPNP)
                    except cv2.error:
                        ok, rv, tv, inliers = False, None, None, None
                    if not ok or inliers is None or len(inliers) < 4 or not np.isfinite(rv).all() or not np.isfinite(tv).all():
                        row['status'] = 'pnp_failed'
                    else:
                        if hasattr(cv2, 'solvePnPRefineLM'):
                            try:
                                refined_r, refined_t = cv2.solvePnPRefineLM(points[inliers[:, 0]], xy[inliers[:, 0]], K, None, rv.copy(), tv.copy())
                                if np.isfinite(refined_r).all() and np.isfinite(refined_t).all():
                                    rv, tv = refined_r, refined_t
                            except cv2.error:
                                pass  # Keep the valid RANSAC estimate.
                        r = cv2.Rodrigues(rv)[0]
                        center = -r.T @ tv.reshape(3)
                        est = np.eye(4)
                        est[:3, :3] = rotation @ r.T
                        est[:3, 3] = scale * rotation @ center + translation
                        row.update(status='ok', pnp_inliers=len(inliers), pnp_inlier_ratio=len(inliers) / len(xy),
                                   rotation_error_deg=rotation_error(est[:3, :3], gt[:3, :3]),
                                   translation_error_m=float(np.linalg.norm(est[:3, 3] - gt[:3, 3])),
                                   estimated_camera_to_world=est.tolist())
        rows.append(row)
    grouped = {'all': summary(rows)}
    for seq in ('seq-03', 'seq-04'):
        grouped[seq] = summary([r for r in rows if r['query'].startswith(seq + '/')])
    (args.output_dir / 'queries.json').write_text(json.dumps(rows, indent=2, allow_nan=False), encoding='utf-8')
    (args.output_dir / 'summary.json').write_text(json.dumps(grouped, indent=2, allow_nan=False), encoding='utf-8')
    with (args.output_dir / 'queries.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]) if rows else ['query'])
        writer.writeheader(); writer.writerows(rows)
    print(json.dumps(grouped, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()

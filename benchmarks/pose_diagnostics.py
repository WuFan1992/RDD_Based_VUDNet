"""Diagnostics for pose benchmarks; geometry precision is separate from estimator inliers."""
import csv
import hashlib
import json
import cv2
from pathlib import Path

import numpy as np
from benchmarks.utils import pose_auc


def _coverage(points, image_size, grid_size):
    """Return threshold-free spatial-coverage summaries for one image.

    Grid occupancy measures support across the image, normalized hull area
    measures spatial extent, and the covariance eigenvalue ratio detects
    near-collinear point layouts that are weak for relative-pose estimation.
    """
    empty = dict(grid_cells=0, grid_occupancy=0., hull_area=0., spread_ratio=0.)
    if points is None or image_size is None:
        return empty
    width, height = map(float, image_size)
    if width <= 0 or height <= 0:
        raise ValueError('image_size must contain positive width and height')
    points = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    valid = (np.isfinite(points).all(axis=1) & (points[:, 0] >= 0) &
             (points[:, 0] <= width) & (points[:, 1] >= 0) & (points[:, 1] <= height))
    points = points[valid]
    if not len(points):
        return empty

    normalized = points / np.array([width, height], dtype=np.float64)
    cells = np.floor(normalized * grid_size).astype(np.int64)
    cells = np.clip(cells, 0, grid_size - 1)
    grid_cells = int(len(np.unique(cells, axis=0)))

    hull_area = 0.
    if len(normalized) >= 3:
        hull = cv2.convexHull(normalized.astype(np.float32))
        hull_area = float(np.clip(abs(cv2.contourArea(hull)), 0., 1.))

    spread_ratio = 0.
    if len(normalized) >= 2:
        centered = normalized - normalized.mean(axis=0, keepdims=True)
        covariance = centered.T @ centered / len(normalized)
        eigenvalues = np.linalg.eigvalsh(covariance)
        if eigenvalues[-1] > 1e-12:
            spread_ratio = float(np.clip(eigenvalues[0] / eigenvalues[-1], 0., 1.))
    return dict(grid_cells=grid_cells, grid_occupancy=grid_cells / float(grid_size ** 2),
                hull_area=hull_area, spread_ratio=spread_ratio)


def _coverage_fields(prefix, points0, points1, image_size0, image_size1, grid_size):
    first = _coverage(points0, image_size0, grid_size)
    second = _coverage(points1, image_size1, grid_size)
    fields = {}
    for name in ('grid_cells', 'grid_occupancy', 'hull_area', 'spread_ratio'):
        fields[f'{prefix}_{name}0'] = first[name]
        fields[f'{prefix}_{name}1'] = second[name]
        fields[f'{prefix}_{name}_mean'] = (first[name] + second[name]) / 2
    return fields


def pair_record(scene, pair_index, image0, image1, epi_errors, inlier_mask,
                translation_error, rotation_error, returned_pose, epi_threshold=1e-4,
                points0=None, points1=None, image_size0=None, image_size1=None,
                coverage_grid_size=8):
    if coverage_grid_size < 1:
        raise ValueError('coverage_grid_size must be positive')
    errors = np.asarray(epi_errors).reshape(-1)
    n = len(errors)
    correct = int((np.isfinite(errors) & (errors < epi_threshold)).sum())
    finite_pose = bool(np.isfinite(translation_error) and np.isfinite(rotation_error))
    success = bool(returned_pose and finite_pose)
    if returned_pose:
        mask = np.asarray(inlier_mask, dtype=bool).reshape(-1)
        if len(mask) != n:
            raise ValueError('Pose estimator inlier mask length differs from match count')
        inliers = int(mask.sum())
    else:
        inliers = 0
    reason = '' if success else ('insufficient_matches' if n < 5 else
                                'estimator_returned_none' if not returned_pose else 'nonfinite_pose_error')
    if (points0 is None) != (points1 is None):
        raise ValueError('points0 and points1 must be provided together')
    points0 = None if points0 is None else np.asarray(points0).reshape(-1, 2)
    points1 = None if points1 is None else np.asarray(points1).reshape(-1, 2)
    if points0 is not None and (len(points0) != n or len(points1) != n):
        raise ValueError('point counts must match the number of match errors')
    inlier_points0 = points0[mask] if returned_pose and points0 is not None else None
    inlier_points1 = points1[mask] if returned_pose and points1 is not None else None
    result = dict(pair_id=hashlib.sha256(f'{image0}|{image1}'.encode()).hexdigest()[:20],
                scene=scene, pair_index=int(pair_index), image0=str(image0), image1=str(image1),
                num_matches=n, num_geometrically_correct=correct,
                matching_precision=correct/n if n else 0., num_inliers=inliers,
                inlier_ratio=inliers/n if n else 0., pose_estimation_success=success,
                failure_reason=reason, rotation_error_deg=float(rotation_error) if success else float('inf'),
                translation_error_deg=float(translation_error) if success else float('inf'),
                pose_error_deg=float(max(translation_error, rotation_error)) if success else float('inf'))
    result.update(_coverage_fields('match', points0, points1, image_size0, image_size1, coverage_grid_size))
    result.update(_coverage_fields('inlier', inlier_points0, inlier_points1,
                                   image_size0, image_size1, coverage_grid_size))
    return result


def summarize_pairs(rows):
    if not rows:
        raise ValueError('Cannot summarize an empty benchmark')
    n = len(rows)
    matches = sum(r['num_matches'] for r in rows)
    success = sum(r['pose_estimation_success'] for r in rows)
    errors = np.asarray([r['pose_error_deg'] for r in rows])
    auc = pose_auc(errors, [5,10,20])
    finite = errors[np.isfinite(errors)]
    return dict(num_pairs=n, total_matches=matches,
                mean_matches=matches/n,
                matching_precision_pair_mean=float(np.mean([r['matching_precision'] for r in rows])),
                matching_precision_match_weighted=sum(r['num_geometrically_correct'] for r in rows)/matches if matches else 0.,
                mean_inliers=sum(r['num_inliers'] for r in rows)/n,
                inlier_ratio_pair_mean=float(np.mean([r['inlier_ratio'] for r in rows])),
                inlier_ratio_match_weighted=sum(r['num_inliers'] for r in rows)/matches if matches else 0.,
                num_pose_success=success, num_pose_failures=n-success,
                pose_estimation_failure_rate=(n-success)/n,
                failure_counts={reason: sum(r['failure_reason']==reason for r in rows)
                                for reason in sorted({r['failure_reason'] for r in rows if r['failure_reason']})},
                pose_error_success_mean_deg=float(finite.mean()) if len(finite) else None,
                pose_error_success_median_deg=float(np.median(finite)) if len(finite) else None,
                pose_error_over_20_rate=float((errors>20).mean()),
                mean_match_grid_occupancy=float(np.mean([r['match_grid_occupancy_mean'] for r in rows])),
                mean_match_hull_area=float(np.mean([r['match_hull_area_mean'] for r in rows])),
                mean_match_spread_ratio=float(np.mean([r['match_spread_ratio_mean'] for r in rows])),
                mean_inlier_grid_occupancy=float(np.mean([r['inlier_grid_occupancy_mean'] for r in rows])),
                mean_inlier_hull_area=float(np.mean([r['inlier_hull_area_mean'] for r in rows])),
                mean_inlier_spread_ratio=float(np.mean([r['inlier_spread_ratio_mean'] for r in rows])),
                auc_5=float(auc[0]), auc_10=float(auc[1]), auc_20=float(auc[2]))


def export_report(output_dir, rows, metadata):
    output_dir = Path(output_dir)
    fieldnames = list(rows[0])

    def write_pair_csv(path, selected_rows):
        with path.open('w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(selected_rows)

    def json_rows(selected_rows):
        # Strict JSON: failed errors are null; CSV keeps inf and explicit
        # success/failure fields so failures remain visible in both formats.
        return [{k: None if isinstance(v, float) and not np.isfinite(v) else v
                 for k, v in row.items()} for row in selected_rows]

    write_pair_csv(output_dir/'pairs.csv', rows)
    (output_dir/'pairs.json').write_text(
        json.dumps(json_rows(rows), indent=2, allow_nan=False), encoding='utf-8')

    over_20_rows = [row for row in rows if row['pose_error_deg'] > 20.0]
    write_pair_csv(output_dir/'over_20_pairs.csv', over_20_rows)
    (output_dir/'over_20_pairs.json').write_text(
        json.dumps(json_rows(over_20_rows), indent=2, allow_nan=False), encoding='utf-8')

    overall = summarize_pairs(rows)
    groups = {scene: summarize_pairs([r for r in rows if r['scene'] == scene])
              for scene in sorted({r['scene'] for r in rows})}
    summary = dict(overall=overall, groups=groups)
    (output_dir/'summary.json').write_text(
        json.dumps(summary, indent=2, allow_nan=False), encoding='utf-8')

    # A flat CSV is convenient for directly comparing B, D, and Ours in a
    # spreadsheet without hand-parsing nested JSON.  failure_counts remains a
    # JSON string because it is the only nested summary field.
    summary_rows = []
    for scope, name, stats in [('overall', 'all', overall),
                               *[('scene', scene, stats) for scene, stats in groups.items()]]:
        flat = {'scope': scope, 'name': name}
        flat.update({key: json.dumps(value, sort_keys=True) if isinstance(value, dict) else value
                     for key, value in stats.items()})
        summary_rows.append(flat)
    with (output_dir/'summary.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0]))
        writer.writeheader()
        writer.writerows(summary_rows)

    # Failed pose estimates have infinite error and intentionally belong in the
    # >20 degree subset, because they are part of the pose-error long tail.
    over_20_summary = dict(
        threshold_deg=20.0,
        num_pairs_over_20=len(over_20_rows),
        fraction_of_all_pairs=len(over_20_rows) / len(rows),
        statistics=summarize_pairs(over_20_rows) if over_20_rows else None,
    )
    (output_dir/'over_20_summary.json').write_text(
        json.dumps(over_20_summary, indent=2, allow_nan=False), encoding='utf-8')
    (output_dir/'manifest.json').write_text(json.dumps(metadata, indent=2, allow_nan=False), encoding='utf-8')
    return summary

"""Diagnostics for pose benchmarks; geometry precision is separate from estimator inliers."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from benchmarks.utils import pose_auc


def pair_record(scene, pair_index, image0, image1, epi_errors, inlier_mask,
                translation_error, rotation_error, returned_pose, epi_threshold=1e-4):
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
    return dict(pair_id=hashlib.sha256(f'{image0}|{image1}'.encode()).hexdigest()[:20],
                scene=scene, pair_index=int(pair_index), image0=str(image0), image1=str(image1),
                num_matches=n, num_geometrically_correct=correct,
                matching_precision=correct/n if n else 0., num_inliers=inliers,
                inlier_ratio=inliers/n if n else 0., pose_estimation_success=success,
                failure_reason=reason, rotation_error_deg=float(rotation_error) if success else float('inf'),
                translation_error_deg=float(translation_error) if success else float('inf'),
                pose_error_deg=float(max(translation_error, rotation_error)) if success else float('inf'))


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
                auc_5=float(auc[0]), auc_10=float(auc[1]), auc_20=float(auc[2]))


def export_report(output_dir, rows, metadata):
    output_dir = Path(output_dir)
    with (output_dir/'pairs.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    # Strict JSON: failed errors are null; CSV keeps inf and success/failure fields.
    serial = [{k: None if isinstance(v, float) and not np.isfinite(v) else v
               for k,v in row.items()} for row in rows]
    (output_dir/'pairs.json').write_text(json.dumps(serial, indent=2, allow_nan=False), encoding='utf-8')
    summary = dict(overall=summarize_pairs(rows),
                   groups={scene:summarize_pairs([r for r in rows if r['scene']==scene])
                           for scene in sorted({r['scene'] for r in rows})})
    (output_dir/'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False), encoding='utf-8')
    (output_dir/'manifest.json').write_text(json.dumps(metadata, indent=2, allow_nan=False), encoding='utf-8')
    return summary

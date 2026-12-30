"""Dataset, sparse-map and reference-only coordinate alignment helpers."""
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree


def images_for(root, seq):
    root = Path(root) / 'imgs'
    candidates = [root / f'seq-{seq:02d}' / f'seq-{seq:02d}', root / f'seq-{seq:02d}']
    for folder in candidates:
        images = sorted(folder.glob('*.color.png'))
        if images:
            return images
    raise FileNotFoundError(f'No images for seq-{seq:02d} under {root}')


def pose_for(image):
    path = Path(str(image).replace('.color.png', '.pose.txt'))
    try:
        pose = np.loadtxt(path, dtype=np.float64)
    except (OSError, ValueError):
        return None
    if pose.shape != (4, 4) or not np.isfinite(pose).all() or not np.allclose(pose[3], [0, 0, 0, 1], atol=1e-4):
        return None
    rot = pose[:3, :3]
    if not np.allclose(rot.T @ rot, np.eye(3), atol=1e-3) or np.linalg.det(rot) < 0.99:
        return None
    return pose


def pose_colmap(image):
    transform = image.cam_from_world
    if callable(transform):
        transform = transform()
    r = np.asarray(transform.rotation.matrix(), dtype=np.float64)
    t = np.asarray(transform.translation, dtype=np.float64)
    return r, t


def similarity(source, target):
    """Umeyama: target = scale * R @ source + t."""
    x, y = np.asarray(source), np.asarray(target)
    if len(x) < 3 or x.shape != y.shape or x.shape[1] != 3:
        raise ValueError('Need at least three paired 3D camera centers for alignment.')
    mx, my = x.mean(axis=0), y.mean(axis=0)
    xc, yc = x - mx, y - my
    if np.linalg.matrix_rank(xc) < 2:
        raise ValueError('Reference camera centers are degenerate.')
    u, d, vt = np.linalg.svd(yc.T @ xc / len(x))
    s = np.eye(3)
    s[-1, -1] = np.linalg.det(u @ vt)
    rotation = u @ s @ vt
    scale = np.sum(d * s.diagonal()) / np.mean(np.sum(xc * xc, axis=1))
    return float(scale), rotation, my - scale * rotation @ mx


def rotation_error(a, b):
    return float(np.degrees(np.arccos(np.clip((np.trace(a @ b.T) - 1) / 2, -1, 1))))


def reference_alignment(reconstruction, ref_paths):
    refs = {p.name: p for p in ref_paths}
    x, y, rotations = [], [], []
    for image in reconstruction.images.values():
        if not image.name.replace('\\', '/').startswith('seq-01/'):
            continue
        path = refs.get(Path(image.name).name)
        gt = pose_for(path) if path else None
        if gt is None:
            continue
        r, t = pose_colmap(image)
        x.append(-r.T @ t)
        y.append(gt[:3, 3])
        rotations.append((r.T, gt[:3, :3]))
    scale, rot, trans = similarity(x, y)
    residual = np.linalg.norm(scale * (np.asarray(x) @ rot.T) + trans - np.asarray(y), axis=1)
    angles = [rotation_error(rot @ a, b) for a, b in rotations]
    return scale, rot, trans, {'reference_poses': len(x), 'scale': scale,
        'rotation': rot.tolist(), 'translation': trans.tolist(),
        'center_residual_m_median': float(np.median(residual)),
        'center_residual_m_p95': float(np.percentile(residual, 95)),
        'orientation_residual_deg_median': float(np.median(angles)),
        'orientation_residual_deg_p95': float(np.percentile(angles, 95))}


def camera_matrix(reconstruction):
    cameras = list(reconstruction.cameras.values())
    if len(cameras) != 1:
        raise ValueError('This benchmark requires exactly one shared camera in the sparse model.')
    camera = cameras[0]
    name = str(camera.model.name if hasattr(camera.model, 'name') else camera.model)
    p = np.asarray(camera.params)
    if name == 'SIMPLE_PINHOLE' and len(p) == 3:
        fx, fy, cx, cy = p[0], p[0], p[1], p[2]
    elif name == 'PINHOLE' and len(p) == 4:
        fx, fy, cx, cy = p
    else:
        raise ValueError(f'Unsupported camera {name}: need an undistorted pinhole model.')
    return np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float64), (camera.width, camera.height)


def map_observations(image, reconstruction):
    xy, ids = [], []
    for point in image.points2D:
        valid = point.has_point3D() if callable(point.has_point3D) else point.has_point3D
        if valid and point.point3D_id in reconstruction.points3D:
            xy.append(point.xy)
            ids.append(point.point3D_id)
    return np.asarray(xy, dtype=np.float64).reshape(-1, 2), np.asarray(ids, dtype=np.int64)


def associate(query_xy, reference_xy, scores, map_xy, map_ids, xyz_by_id, radius):
    """Associate reference detections to nearby registered COLMAP observations."""
    if not len(map_xy) or not len(reference_xy):
        return np.empty((0, 2)), np.empty((0, 3))
    distance, indices = cKDTree(map_xy).query(reference_xy, distance_upper_bound=radius)
    candidates = [i for i in range(len(distance)) if np.isfinite(distance[i])]
    # One 3D point and one query coordinate per PnP correspondence.
    candidates.sort(key=lambda i: (distance[i], -scores[i], i))
    used_ids, used_query, pairs = set(), set(), []
    for i in candidates:
        pid = int(map_ids[indices[i]])
        q = tuple(query_xy[i])
        if pid not in used_ids and q not in used_query and pid in xyz_by_id:
            used_ids.add(pid); used_query.add(q); pairs.append((query_xy[i], xyz_by_id[pid]))
    if not pairs:
        return np.empty((0, 2)), np.empty((0, 3))
    return np.asarray([p[0] for p in pairs], np.float64), np.asarray([p[1] for p in pairs], np.float64)

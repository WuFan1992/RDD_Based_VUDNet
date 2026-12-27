"""PyCOLMAP 0.6-compatible triangulation and localization helpers.

The project is evaluated on Windows/Python 3.9, where HLoc v1.4 is the
compatible HLoc release.  HLoc v1.4 predates the PyCOLMAP 0.6 camera/pose API,
so its bundled ``triangulation`` and ``localize_sfm`` modules cannot be used
unchanged.  This module keeps HLoc's HDF5 and COLMAP database conventions but
uses the PyCOLMAP 0.6 API explicitly.  It does not patch site-packages.
"""

from __future__ import annotations

from collections import defaultdict
import pickle
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple, Union

import numpy as np

# HLoc v1.4 still references this NumPy alias while defining its SQLite helper.
if not hasattr(np, "NaN"):
    np.NaN = np.nan

import pycolmap
from tqdm import tqdm

from hloc import logger
from hloc.utils.database import COLMAPDatabase
from hloc.utils.io import get_keypoints, get_matches
from hloc.utils.parsers import parse_retrieval


def _camera_model_id(camera: pycolmap.Camera) -> int:
    """Convert PyCOLMAP's CameraModelId enum into COLMAP's integer model id."""
    model = camera.model
    return int(getattr(model, "value", model))


def _to_homogeneous(points: np.ndarray) -> np.ndarray:
    return np.pad(points, ((0, 0), (0, 1)), constant_values=1.0)


def _pose_to_submission_fields(pose: pycolmap.Rigid3d) -> Tuple[np.ndarray, np.ndarray]:
    # PyCOLMAP 0.6 exposes quaternions in xyzw order, while COLMAP submission
    # files use qwxyz.
    quaternion_xyzw = np.asarray(pose.rotation.quat, dtype=np.float64)
    quaternion_wxyz = quaternion_xyzw[[3, 0, 1, 2]]
    return quaternion_wxyz, np.asarray(pose.translation, dtype=np.float64)


def _geometric_errors(
    camera0: pycolmap.Camera,
    camera1: pycolmap.Camera,
    image0: pycolmap.Image,
    image1: pycolmap.Image,
    keypoints0: np.ndarray,
    keypoints1: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Symmetric epipolar distances in normalized camera coordinates."""
    normalized0 = np.asarray(camera0.cam_from_img(keypoints0), dtype=np.float64)
    normalized1 = np.asarray(camera1.cam_from_img(keypoints1), dtype=np.float64)
    image1_from_image0 = image1.cam_from_world * image0.cam_from_world.inverse()
    essential = np.asarray(image1_from_image0.essential_matrix(), dtype=np.float64)

    homogeneous0 = _to_homogeneous(normalized0)
    homogeneous1 = _to_homogeneous(normalized1)
    line1 = homogeneous0 @ essential.T
    line0 = homogeneous1 @ essential
    distance = np.abs(np.sum(homogeneous0 * line0, axis=1))
    eps = np.finfo(np.float64).eps
    error0 = distance / np.maximum(np.linalg.norm(line0[:, :2], axis=1), eps)
    error1 = distance / np.maximum(np.linalg.norm(line1[:, :2], axis=1), eps)
    return error0, error1


def _normalized_threshold(camera: pycolmap.Camera, uncertainty: Optional[float], max_error: float) -> float:
    uncertainty = 1.0 if uncertainty is None else float(uncertainty)
    if hasattr(camera, "cam_from_img_threshold"):
        return float(camera.cam_from_img_threshold(uncertainty * max_error))
    return uncertainty * max_error / float(camera.mean_focal_length())


def _parse_query_lists(paths: Union[str, Path]) -> List[Tuple[str, pycolmap.Camera]]:
    """Parse Aachen query intrinsics with PyCOLMAP 0.6 keyword construction."""
    pattern = Path(paths)
    files = sorted(pattern.parent.glob(pattern.name))
    if not files:
        raise FileNotFoundError(f"No query-intrinsics file matches: {pattern}")

    queries: List[Tuple[str, pycolmap.Camera]] = []
    for file_path in files:
        with file_path.open("r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                values = line.split()
                if not values or values[0].startswith("#"):
                    continue
                if len(values) < 5:
                    raise ValueError(f"{file_path}:{line_number} has invalid query intrinsics.")
                name, model, width, height, *params = values
                camera = pycolmap.Camera(
                    model=model,
                    width=int(width),
                    height=int(height),
                    params=np.asarray(params, dtype=np.float64),
                )
                queries.append((name, camera))
    if not queries:
        raise ValueError(f"No queries were found in: {pattern}")
    logger.info("Imported %d queries from %d intrinsics file(s).", len(queries), len(files))
    return queries


def create_db_from_model(
    reconstruction: pycolmap.Reconstruction, database_path: Path
) -> Dict[str, int]:
    """Create the COLMAP database required for fixed-pose triangulation."""
    if database_path.exists():
        logger.warning("The database already exists, deleting it.")
        database_path.unlink()

    database = COLMAPDatabase.connect(database_path)
    database.create_tables()
    for camera_id, camera in reconstruction.cameras.items():
        database.add_camera(
            _camera_model_id(camera),
            camera.width,
            camera.height,
            camera.params,
            camera_id=camera_id,
            prior_focal_length=True,
        )
    for image_id, image in reconstruction.images.items():
        database.add_image(image.name, image.camera_id, image_id=image_id)
    database.commit()
    database.close()
    return {image.name: image_id for image_id, image in reconstruction.images.items()}


def import_features(image_ids: Dict[str, int], database_path: Path, features_path: Path) -> None:
    logger.info("Importing PosA keypoints into the COLMAP database...")
    database = COLMAPDatabase.connect(database_path)
    for image_name, image_id in tqdm(image_ids.items(), desc="Import PosA keypoints"):
        # HLoc feature coordinates are pixel-centred; COLMAP stores corners.
        database.add_keypoints(image_id, get_keypoints(features_path, image_name) + 0.5)
    database.commit()
    database.close()


def import_matches(
    image_ids: Dict[str, int],
    database_path: Path,
    pairs_path: Path,
    matches_path: Path,
) -> None:
    logger.info("Importing PosA matches into the COLMAP database...")
    with pairs_path.open("r", encoding="utf-8") as handle:
        pairs = [line.split() for line in handle if line.strip()]

    database = COLMAPDatabase.connect(database_path)
    imported = set()
    for name0, name1 in tqdm(pairs, desc="Import PosA matches"):
        image_id0, image_id1 = image_ids[name0], image_ids[name1]
        unordered = tuple(sorted((image_id0, image_id1)))
        if unordered in imported:
            continue
        matches, _ = get_matches(matches_path, name0, name1)
        database.add_matches(image_id0, image_id1, matches)
        imported.add(unordered)
    database.commit()
    database.close()


def geometric_verification(
    image_ids: Dict[str, int],
    reconstruction: pycolmap.Reconstruction,
    database_path: Path,
    features_path: Path,
    pairs_path: Path,
    matches_path: Path,
    max_error: float = 4.0,
) -> None:
    """Keep only matches geometrically consistent with the fixed reference poses."""
    logger.info("Performing fixed-pose geometric verification of PosA matches...")
    retrieval = parse_retrieval(pairs_path)
    database = COLMAPDatabase.connect(database_path)
    verified = set()
    ratios: List[float] = []

    for name0, names1 in tqdm(retrieval.items(), desc="Geometric verification"):
        image_id0 = image_ids[name0]
        image0 = reconstruction.images[image_id0]
        camera0 = reconstruction.cameras[image0.camera_id]
        keypoints0, noise0 = get_keypoints(features_path, name0, return_uncertainty=True)

        for name1 in names1:
            image_id1 = image_ids[name1]
            unordered = tuple(sorted((image_id0, image_id1)))
            if unordered in verified:
                continue
            verified.add(unordered)

            image1 = reconstruction.images[image_id1]
            camera1 = reconstruction.cameras[image1.camera_id]
            keypoints1, noise1 = get_keypoints(features_path, name1, return_uncertainty=True)
            matches, _ = get_matches(matches_path, name0, name1)
            if len(matches) == 0:
                database.add_two_view_geometry(image_id0, image_id1, matches)
                continue

            error0, error1 = _geometric_errors(
                camera0,
                camera1,
                image0,
                image1,
                keypoints0[matches[:, 0]],
                keypoints1[matches[:, 1]],
            )
            valid = (error0 <= _normalized_threshold(camera0, noise0, max_error)) & (
                error1 <= _normalized_threshold(camera1, noise1, max_error)
            )
            database.add_two_view_geometry(image_id0, image_id1, matches[valid])
            ratios.append(float(valid.mean()))

    database.commit()
    database.close()
    if ratios:
        values = np.asarray(ratios) * 100.0
        logger.info(
            "Valid two-view matches (mean/median/min/max): %.2f / %.2f / %.2f / %.2f%%.",
            values.mean(),
            np.median(values),
            values.min(),
            values.max(),
        )


def triangulate_main(
    sfm_dir: Union[str, Path],
    reference_model: Union[str, Path],
    image_dir: Union[str, Path],
    pairs: Union[str, Path],
    features: Union[str, Path],
    matches: Union[str, Path],
    max_error: float = 4.0,
    low_memory: bool = False,
) -> pycolmap.Reconstruction:
    """Build the PosA reference model while retaining the official camera poses."""
    sfm_dir = Path(sfm_dir)
    reference_model, image_dir = Path(reference_model), Path(image_dir)
    pairs, features, matches = Path(pairs), Path(features), Path(matches)
    for path in (reference_model, image_dir, pairs, features, matches):
        if not path.exists():
            raise FileNotFoundError(path)

    sfm_dir.mkdir(parents=True, exist_ok=True)
    database_path = sfm_dir / "database.db"
    reference = pycolmap.Reconstruction(str(reference_model))
    image_ids = create_db_from_model(reference, database_path)
    import_features(image_ids, database_path, features)
    import_matches(image_ids, database_path, pairs, matches)
    geometric_verification(image_ids, reference, database_path, features, pairs, matches, max_error)

    options = pycolmap.IncrementalPipelineOptions()
    if low_memory:
        # Aachen has millions of observations.  The final global BA creates a
        # very large Ceres problem even though all reference camera poses are
        # known.  The individual-image triangulation above remains active;
        # only this optional global refine/retriangulate cycle is skipped.
        options.ba_global_max_refinements = 0
        options.ba_global_max_num_iterations = 0
        options.ba_refine_focal_length = False
        options.ba_refine_principal_point = False
        options.ba_refine_extra_params = False
        options.extract_colors = False
        options.num_threads = 1
        logger.warning(
            "Low-memory triangulation: skipping final global BA. "
            "Use only when full triangulation exceeds available RAM."
        )

    logger.info("Triangulating the PosA reference model...")
    try:
        reconstruction = pycolmap.triangulate_points(
            reference,
            str(database_path),
            str(image_dir),
            str(sfm_dir),
            clear_points=True,
            options=options,
            refine_intrinsics=False,
        )
    except MemoryError as exc:
        if not low_memory:
            raise MemoryError(
                "COLMAP exhausted RAM during Aachen's final global bundle adjustment. "
                "Re-run with --triangulation-mode low-memory, or run the default "
                "full mode on a high-memory node for the paper-comparable model."
            ) from exc
        raise
    logger.info("Finished PosA triangulation:\n%s", reconstruction.summary())
    return reconstruction


def _pose_from_cluster(
    reconstruction: pycolmap.Reconstruction,
    query_camera: pycolmap.Camera,
    database_ids: Iterable[int],
    query_name: str,
    features_path: Path,
    matches_path: Path,
    ransac_threshold: float,
) -> Tuple[Optional[dict], dict]:
    keypoints_query = get_keypoints(features_path, query_name) + 0.5
    keypoint_to_points3d: Dict[int, List[int]] = defaultdict(list)
    match_count = 0

    for database_id in database_ids:
        database_image = reconstruction.images[database_id]
        if database_image.num_points3D == 0:
            continue
        point_ids = np.asarray(
            [point.point3D_id if point.has_point3D() else -1 for point in database_image.points2D],
            dtype=np.int64,
        )
        matches, _ = get_matches(matches_path, query_name, database_image.name)
        matches = matches[point_ids[matches[:, 1]] != -1]
        match_count += len(matches)
        for query_index, database_index in matches:
            point_id = int(point_ids[database_index])
            if point_id not in keypoint_to_points3d[query_index]:
                keypoint_to_points3d[query_index].append(point_id)

    query_indices = [index for index, point_ids in keypoint_to_points3d.items() for _ in point_ids]
    point_ids = [point_id for ids in keypoint_to_points3d.values() for point_id in ids]
    if not query_indices:
        return None, {"num_matches": match_count, "num_2d3d": 0}

    points2d = np.asarray(keypoints_query[query_indices], dtype=np.float64)
    points3d = np.asarray([reconstruction.points3D[point_id].xyz for point_id in point_ids], dtype=np.float64)
    pose = pycolmap.absolute_pose_estimation(
        points2d,
        points3d,
        query_camera,
        estimation_options={"ransac": {"max_error": float(ransac_threshold)}},
    )
    return pose, {"num_matches": match_count, "num_2d3d": len(query_indices)}


def localize_main(
    reference_sfm: Union[str, Path],
    queries: Union[str, Path],
    retrieval: Union[str, Path],
    features: Union[str, Path],
    matches: Union[str, Path],
    results: Union[str, Path],
    ransac_thresh: float = 12.0,
) -> Path:
    """Estimate query poses and write HLoc/Visual-Localization-Benchmark poses."""
    reference_sfm, retrieval, features, matches, results = map(
        Path, (reference_sfm, retrieval, features, matches, results)
    )
    query_list = _parse_query_lists(queries)
    retrieval_dict = parse_retrieval(retrieval)
    reconstruction = pycolmap.Reconstruction(str(reference_sfm))
    database_name_to_id = {image.name: image_id for image_id, image in reconstruction.images.items()}

    poses: Dict[str, pycolmap.Rigid3d] = {}
    logs: Dict[str, object] = {"features": str(features), "matches": str(matches), "retrieval": str(retrieval), "loc": {}}
    logger.info("Localizing Aachen queries with PosA...")
    for query_name, query_camera in tqdm(query_list, desc="PosA localization"):
        database_ids = [
            database_name_to_id[name]
            for name in retrieval_dict.get(query_name, [])
            if name in database_name_to_id
        ]
        if not database_ids:
            logger.warning("No valid retrieved database image for %s; skipping.", query_name)
            continue

        pose_result, query_log = _pose_from_cluster(
            reconstruction,
            query_camera,
            database_ids,
            query_name,
            features,
            matches,
            ransac_thresh,
        )
        if pose_result is None:
            # Match HLoc's fallback behaviour so that all submitted queries
            # receive a valid pose even when PnP cannot be estimated.
            poses[query_name] = reconstruction.images[database_ids[0]].cam_from_world
            query_log["success"] = False
        else:
            poses[query_name] = pose_result["cam_from_world"]
            query_log["success"] = True
            query_log["num_inliers"] = int(pose_result["num_inliers"])
        logs["loc"][query_name] = query_log

    results.parent.mkdir(parents=True, exist_ok=True)
    logger.info("Localized %d / %d queries. Writing %s", len(poses), len(query_list), results)
    with results.open("w", encoding="utf-8") as handle:
        for query_name, pose in poses.items():
            qvec, tvec = _pose_to_submission_fields(pose)
            handle.write(
                f"{query_name.split('/')[-1]} "
                f"{' '.join(map(str, qvec))} {' '.join(map(str, tvec))}\n"
            )

    # Logs are useful but must never make a completed benchmark run fail.
    logs_path = Path(f"{results}_logs.pkl")
    try:
        with logs_path.open("wb") as handle:
            pickle.dump(logs, handle)
    except (pickle.PicklingError, TypeError) as exc:
        logger.warning("Could not save optional localization logs to %s: %s", logs_path, exc)
    return results

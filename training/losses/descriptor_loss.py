import torch
import torch.nn.functional as F
from torch import nn


def generate_candidate_patches(points_B, num_candidate_patches, patch_size, min_patch_points):
    """Generate square patches and return correspondence indices inside each patch."""
    if points_B.ndim != 2 or points_B.shape[-1] != 2 or points_B.numel() == 0:
        return []
    if num_candidate_patches <= 0 or patch_size <= 0:
        return []
    points = points_B.float()
    min_xy, max_xy = points.min(dim=0).values, points.max(dim=0).values
    patch_size = float(patch_size)
    upper = torch.maximum(min_xy, max_xy - patch_size)
    patches = []
    for _ in range(num_candidate_patches):
        top_left = min_xy + torch.rand(2, device=points.device) * (upper - min_xy)
        inside = ((points[:, 0] >= top_left[0]) & (points[:, 0] < top_left[0] + patch_size)
                  & (points[:, 1] >= top_left[1]) & (points[:, 1] < top_left[1] + patch_size))
        indices = torch.where(inside)[0]
        if indices.numel() >= min_patch_points:
            patches.append(indices)
    return patches


def _remaining_indices(similarity, removed_indices):
    removed = torch.as_tensor(removed_indices, dtype=torch.long, device=similarity.device).flatten()
    removed = torch.unique(removed[(removed >= 0) & (removed < similarity.shape[0])])
    keep = torch.ones(similarity.shape[1], dtype=torch.bool, device=similarity.device)
    keep[removed] = False
    return removed, torch.where(keep)[0]


def compute_patch_confusion_score(similarity, removed_indices, margin_confusion, beta):
    removed, remaining = _remaining_indices(similarity, removed_indices)
    if removed.numel() == 0 or remaining.numel() == 0 or beta <= 0:
        return similarity.new_zeros(())
    positive = similarity[remaining, remaining]
    orphan = torch.logsumexp(beta * similarity[removed][:, remaining], dim=0) / beta
    return F.relu(margin_confusion + orphan - positive).mean()


def select_hard_patches(similarity, candidate_patches, num_hard_patches, margin_confusion, beta):
    if num_hard_patches <= 0:
        return []
    scored = [(compute_patch_confusion_score(similarity, patch, margin_confusion, beta).detach(), patch)
              for patch in candidate_patches]
    scored.sort(key=lambda item: item[0].item(), reverse=True)
    return [patch for _, patch in scored[:num_hard_patches]]


def compute_orphan_loss(similarity, removed_indices, margin, beta):
    removed, remaining = _remaining_indices(similarity, removed_indices)
    if removed.numel() == 0 or remaining.numel() == 0 or beta <= 0:
        return similarity.new_zeros(())
    positive = similarity[remaining, remaining]
    orphan = torch.logsumexp(beta * similarity[removed][:, remaining], dim=0) / beta
    return F.relu(margin + orphan - positive).mean()


def compute_hard_patch_orphan_loss(similarity, candidate_patches, num_hard_patches,
                                   margin_confusion, margin, beta,
                                   return_metrics=False, return_details=False):
    hard_patches = select_hard_patches(
        similarity.detach(), candidate_patches, num_hard_patches, margin_confusion, beta
    )
    zero = similarity.sum() * 0.0
    if not hard_patches:
        result = zero, zero, zero, zero, zero, zero
        details = {
            'active_orphan_fraction': zero.detach(),
            'mean_positive_minus_orphan': zero.detach(),
        }
        return result + (details,) if return_details else (result if return_metrics else zero)

    losses = [compute_orphan_loss(similarity, patch, margin, beta) for patch in hard_patches]
    orphan_loss = torch.stack(losses).mean()
    scores = torch.stack([
        compute_patch_confusion_score(similarity.detach(), patch, margin_confusion, beta)
        for patch in hard_patches
    ])
    active, gaps, values = [], [], []
    detached = similarity.detach()
    for patch in hard_patches:
        removed, remaining = _remaining_indices(detached, patch)
        if removed.numel() and remaining.numel():
            positive = detached[remaining, remaining]
            orphan = torch.logsumexp(beta * detached[removed][:, remaining], dim=0) / beta
            active.append((margin + orphan - positive > 0).float().mean())
            gaps.append((positive - orphan).mean())
            values.append(torch.stack((positive.mean(), orphan.mean(), (orphan > positive).float().mean())))
    mean_positive, mean_orphan, ratio = torch.stack(values).mean(0) if values else (zero, zero, zero)
    details = {
        'active_orphan_fraction': torch.stack(active).mean() if active else zero.detach(),
        'mean_positive_minus_orphan': torch.stack(gaps).mean() if gaps else zero.detach(),
    }
    result = orphan_loss, scores.mean(), scores.max(), mean_positive, mean_orphan, ratio
    return result + (details,) if return_details else (result if return_metrics else orphan_loss)


def _dual_softmax_log_confidence(logits):
    """Return the bidirectional log-confidence of ordered GT matches."""
    return (F.log_softmax(logits.float(), dim=-2).diagonal()
            + F.log_softmax(logits.float(), dim=-1).diagonal())


def dual_softmax_loss_from_similarity(dist_mat, correspondence_weights=None):
    """Focal Dual-Softmax objective, optionally reweighted per GT match.

    ``correspondence_weights`` is deliberately detached by the caller.  When
    omitted, this is bit-for-bit the original mean-reduced objective used by
    methods A/B/C/D/E.
    """
    if dist_mat.numel() == 0:
        return dist_mat.sum() * 0.0
    log_conf = _dual_softmax_log_confidence(dist_mat)
    positive_confidence = log_conf.exp()
    per_correspondence = -0.25 * (1.0 - positive_confidence).pow(2) * log_conf
    if correspondence_weights is None:
        return per_correspondence.mean()
    if (correspondence_weights.ndim != 1
            or correspondence_weights.shape[0] != per_correspondence.shape[0]):
        raise ValueError('correspondence_weights must have shape [number_of_matches]')
    if not torch.isfinite(correspondence_weights).all() or (correspondence_weights < 0).any():
        raise ValueError('correspondence_weights must be finite and nonnegative')
    return (per_correspondence * correspondence_weights.detach().to(
        device=per_correspondence.device, dtype=per_correspondence.dtype
    )).mean()


def spatial_confidence_balance_weights(
        logits, points0, points1, image_size0, image_size1, grid_size=8):
    """Return detached per-match weights from spatial Dual-Softmax imbalance.

    The method uses only the current capped Dual-Softmax confidence and the
    already-available 2D GT correspondence coordinates.  A cell's confidence
    mass is divided by its GT-support mass, so a cell with many valid
    correspondences is not penalised merely for being dense.  All outputs are
    detached: the descriptor cannot game the weighting rule.
    """
    if logits.ndim != 2 or logits.shape[0] != logits.shape[1]:
        raise ValueError('logits must be a square matrix')
    if grid_size < 1:
        raise ValueError('spatial confidence grid_size must be at least one')
    count = logits.shape[0]
    if points0 is None or points1 is None or image_size0 is None or image_size1 is None:
        raise ValueError('spatial confidence balancing requires points and feature-map sizes')
    if (points0.ndim != 2 or points1.ndim != 2
            or points0.shape != (count, 2) or points1.shape != (count, 2)):
        raise ValueError('spatial confidence points must have shape [number_of_matches, 2]')

    def dimensions(image_size, name):
        if len(image_size) != 2:
            raise ValueError(f'{name} must be (width, height)')
        width, height = (int(image_size[0]), int(image_size[1]))
        if width <= 0 or height <= 0:
            raise ValueError(f'{name} must contain positive dimensions')
        return width, height

    width0, height0 = dimensions(image_size0, 'image_size0')
    width1, height1 = dimensions(image_size1, 'image_size1')
    zero = logits.sum() * 0.0
    if not count:
        return logits.new_zeros((0,)).detach(), {
            'spatial_confidence_balance_enabled': zero.detach(),
            'spatial_confidence_weight_std': zero.detach(),
            'spatial_confidence_weight_max': zero.detach(),
        }

    with torch.no_grad():
        confidence = _dual_softmax_log_confidence(logits).exp().detach()
        eps = torch.finfo(confidence.dtype).eps

        def confidence_ratio(points, width, height):
            points = points.detach().to(device=logits.device, dtype=confidence.dtype)
            if not torch.isfinite(points).all():
                raise ValueError('spatial confidence points must be finite')
            cell_x = torch.floor(points[:, 0] * grid_size / width).long()
            cell_y = torch.floor(points[:, 1] * grid_size / height).long()
            cell_x = cell_x.clamp(0, grid_size - 1)
            cell_y = cell_y.clamp(0, grid_size - 1)
            cell_ids = cell_y * grid_size + cell_x
            num_cells = grid_size * grid_size
            support = confidence.new_zeros(num_cells)
            mass = confidence.new_zeros(num_cells)
            support.scatter_add_(0, cell_ids, torch.ones_like(confidence))
            mass.scatter_add_(0, cell_ids, confidence)
            # h_g / pi_g equals the cell's mean confidence divided by the
            # image-pair mean confidence.  This form avoids a separate
            # normalisation and remains defined only on supported cells.
            local_mean = mass / support.clamp_min(1.0)
            return local_mean[cell_ids] / confidence.mean().clamp_min(eps)

        ratio0 = confidence_ratio(points0, width0, height0)
        ratio1 = confidence_ratio(points1, width1, height1)
        raw_weights = torch.rsqrt((ratio0 * ratio1).clamp_min(eps))
        weights = raw_weights / raw_weights.mean().clamp_min(eps)
        weights = weights.detach()

    return weights, {
        'spatial_confidence_balance_enabled': logits.new_ones(()).detach(),
        'spatial_confidence_weight_std': weights.std(unbiased=False).detach(),
        'spatial_confidence_weight_max': weights.max().detach(),
    }


def _cap_positive_logits(logits, positive_cap, inv_temp):
    """Preserve the original fixed-cap forward and backward behaviour."""
    positive = logits.diagonal()
    limit = logits.new_tensor(positive_cap * inv_temp)
    # At equality, use the constant branch so the positive receives no more
    # attraction once it reaches the cap.
    capped = torch.where(positive < limit, positive, limit)
    return logits.diagonal_scatter(capped)


def _skew_symmetric(vector):
    """Return cross-product matrices for vectors with shape [..., 3]."""
    x, y, z = vector.unbind(dim=-1)
    zero = torch.zeros_like(x)
    row0 = torch.stack((zero, -z, y), dim=-1)
    row1 = torch.stack((z, zero, -x), dim=-1)
    row2 = torch.stack((-y, x, zero), dim=-1)
    return torch.stack((row0, row1, row2), dim=-2)


def pose_jacobians_from_correspondences(
        points0, points1, intrinsics0, intrinsics1, pose01, point_stride=1,
        bbox0=None, bbox1=None):
    """Compute 5-DoF epipolar Jacobians for GT correspondences.

    Points are feature-map coordinates in the (possibly cropped) training
    images. ``point_stride`` maps them back to local pixels. ``bbox0`` and
    ``bbox1`` are optional crop origins in the dataset's ``(row, column)``
    convention; they map local pixels back to the full-image coordinates of
    the supplied intrinsics.  The final ``+0.5`` matches ``warp_se3``'s
    pixel-centre convention. The five columns represent a 3-DoF rotation
    perturbation and a 2-DoF perturbation of the unit translation direction.
    This function depends only on GT geometry, never on detector scores.
    """
    if points0.ndim != 2 or points0.shape != points1.shape or points0.shape[-1] != 2:
        raise ValueError('points0 and points1 must have shape [N, 2]')
    if intrinsics0.shape != (3, 3) or intrinsics1.shape != (3, 3):
        raise ValueError('intrinsics must have shape [3, 3]')
    if pose01.shape[-2:] != (4, 4):
        raise ValueError('pose01 must have shape [4, 4]')
    if point_stride <= 0:
        raise ValueError('point_stride must be positive')

    dtype = (points0.dtype if points0.is_floating_point()
             and points0.dtype not in (torch.float16, torch.bfloat16)
             else torch.float32)
    def crop_offset(bbox, name):
        if bbox is None:
            return torch.zeros(2, device=points0.device, dtype=dtype)
        bbox = torch.as_tensor(bbox, device=points0.device, dtype=dtype).reshape(-1)
        if bbox.numel() != 2:
            raise ValueError(f'{name} must have shape [2] in (row, column) order')
        # Dataset bboxes are (row, column), whereas points are (x, y).
        return bbox[[1, 0]]

    points0 = (points0.to(dtype=dtype) * float(point_stride)
               + crop_offset(bbox0, 'bbox0') + 0.5)
    points1 = (points1.to(dtype=dtype) * float(point_stride)
               + crop_offset(bbox1, 'bbox1') + 0.5)
    intrinsics0 = intrinsics0.to(device=points0.device, dtype=dtype)
    intrinsics1 = intrinsics1.to(device=points0.device, dtype=dtype)
    pose01 = pose01.to(device=points0.device, dtype=dtype)

    ones = torch.ones((points0.shape[0], 1), device=points0.device, dtype=dtype)
    homogeneous0 = torch.cat((points0, ones), dim=1)
    homogeneous1 = torch.cat((points1, ones), dim=1)
    rays0 = torch.linalg.solve(intrinsics0, homogeneous0.t()).t()
    rays1 = torch.linalg.solve(intrinsics1, homogeneous1.t()).t()
    eps = torch.finfo(dtype).eps
    rays0 = rays0 / rays0[:, 2:3].clamp_min(eps)
    rays1 = rays1 / rays1[:, 2:3].clamp_min(eps)

    rotation = pose01[:3, :3]
    translation = pose01[:3, 3]
    translation_norm = torch.linalg.vector_norm(translation)
    if translation_norm.detach().item() <= eps:
        return None
    translation = translation / translation_norm
    rotated_rays0 = rays0 @ rotation.t()

    # dr / d(theta), for R(theta) = Exp([theta]x) R.
    rotation_jacobian = -torch.einsum(
        'ni,ij,njk->nk', rays1, _skew_symmetric(translation),
        _skew_symmetric(rotated_rays0),
    )

    # Deterministic tangent basis for the unit translation direction. Choosing
    # the least-aligned coordinate axis avoids a near-zero cross product.
    axis = torch.argmin(translation.abs())
    reference = torch.zeros_like(translation)
    reference[axis] = 1
    tangent1 = torch.linalg.cross(translation, reference)
    tangent1 = tangent1 / torch.linalg.vector_norm(tangent1).clamp_min(eps)
    tangent2 = torch.linalg.cross(translation, tangent1)
    tangent_basis = torch.stack((tangent1, tangent2), dim=1)
    translation_jacobian = torch.linalg.cross(rotated_rays0, rays1) @ tangent_basis
    return torch.cat((rotation_jacobian, translation_jacobian), dim=1)


def _feature_points_to_camera_rays(points, intrinsics, point_stride=1, bbox=None):
    """Map crop-local descriptor coordinates to normalized camera rays."""
    if points.ndim != 2 or points.shape[-1] != 2:
        raise ValueError('points must have shape [N, 2]')
    if intrinsics.shape != (3, 3):
        raise ValueError('intrinsics must have shape [3, 3]')
    if point_stride <= 0:
        raise ValueError('point_stride must be positive')

    dtype = (points.dtype if points.is_floating_point()
             and points.dtype not in (torch.float16, torch.bfloat16)
             else torch.float32)
    if bbox is None:
        offset = torch.zeros(2, device=points.device, dtype=dtype)
    else:
        bbox = torch.as_tensor(bbox, device=points.device, dtype=dtype).reshape(-1)
        if bbox.numel() != 2:
            raise ValueError('bbox must have shape [2] in (row, column) order')
        offset = bbox[[1, 0]]

    pixels = points.to(dtype=dtype) * float(point_stride) + offset + 0.5
    ones = torch.ones((points.shape[0], 1), device=points.device, dtype=dtype)
    homogeneous = torch.cat((pixels, ones), dim=1)
    rays = torch.linalg.solve(
        intrinsics.to(device=points.device, dtype=dtype), homogeneous.t()
    ).t()
    return rays / rays[:, 2:3].clamp_min(torch.finfo(dtype).eps)


def epipolar_residuals_from_correspondences(
        points0, points1, intrinsics0, intrinsics1, pose01, point_stride=1,
        bbox0=None, bbox1=None):
    """Return signed GT-pose epipolar residuals for arbitrary predicted pairs."""
    if points0.shape != points1.shape or points0.ndim != 2 or points0.shape[-1] != 2:
        raise ValueError('points0 and points1 must have shape [N, 2]')
    if pose01.shape[-2:] != (4, 4):
        raise ValueError('pose01 must have shape [4, 4]')
    rays0 = _feature_points_to_camera_rays(
        points0, intrinsics0, point_stride=point_stride, bbox=bbox0
    )
    rays1 = _feature_points_to_camera_rays(
        points1, intrinsics1, point_stride=point_stride, bbox=bbox1
    )
    dtype = rays0.dtype
    pose01 = pose01.to(device=rays0.device, dtype=dtype)
    translation = pose01[:3, 3]
    translation_norm = torch.linalg.vector_norm(translation)
    if translation_norm.detach().item() <= torch.finfo(dtype).eps:
        return None
    essential = _skew_symmetric(translation / translation_norm) @ pose01[:3, :3]
    return torch.einsum('ni,ij,nj->n', rays1, essential, rays0)


def _pvgr_cell_ids(points, image_size, grid_size):
    """Return fixed-grid ids for descriptor-map coordinates."""
    if image_size is None or len(image_size) != 2:
        raise ValueError('PVGR requires image sizes as (width, height)')
    width, height = int(image_size[0]), int(image_size[1])
    if width <= 0 or height <= 0:
        raise ValueError('PVGR image sizes must be positive')
    cell_x = torch.floor(points[:, 0] * grid_size / width).long().clamp(0, grid_size - 1)
    cell_y = torch.floor(points[:, 1] * grid_size / height).long().clamp(0, grid_size - 1)
    return cell_y * grid_size + cell_x


def _pvgr_recovery_scores(confidence, cell_ids, grid_size, min_support):
    """Score only cells that are uniformly weak, not cells with a strong peak."""
    num_cells = grid_size * grid_size
    support = confidence.new_zeros(num_cells)
    mass = confidence.new_zeros(num_cells)
    support.scatter_add_(0, cell_ids, torch.ones_like(confidence))
    mass.scatter_add_(0, cell_ids, confidence)
    local_mean = mass / support.clamp_min(1.0)
    local_max = confidence.new_full((num_cells,), -torch.inf)
    for cell in range(num_cells):
        values = confidence[cell_ids == cell]
        if values.numel():
            local_max[cell] = values.max()

    supported = support >= min_support
    scores = confidence.new_zeros(num_cells)
    if not supported.any():
        return scores, support
    eps = torch.finfo(confidence.dtype).eps
    mean_reference = local_mean[supported].median().clamp_min(eps)
    peak_reference = local_max[supported].median().clamp_min(eps)
    relative_strength = torch.maximum(
        local_mean / mean_reference,
        local_max / peak_reference,
    )
    scores[supported] = (1.0 - relative_strength[supported]).clamp_min(0.0)
    return scores, support


def _pvgr_diverse_anchors(confidence, eligible, cell_ids0, cell_ids1, max_anchors):
    """Keep high-confidence anchors spatially diverse in both images."""
    selected = []
    used0, used1 = set(), set()
    for index in torch.argsort(confidence, descending=True).tolist():
        if not bool(eligible[index]):
            continue
        cell0, cell1 = int(cell_ids0[index]), int(cell_ids1[index])
        if cell0 in used0 or cell1 in used1:
            continue
        selected.append(index)
        used0.add(cell0)
        used1.add(cell1)
        if len(selected) >= max_anchors:
            break
    return selected


def pose_validated_grid_recovery_weights(
        logits, points0, points1, image_size0, image_size1, geometry,
        grid_size=8, min_grid_support=4, max_anchors=32, min_anchors=8,
        candidates_per_grid=2, max_recovery_points=8, match_tolerance=1.5,
        loss_strength=0.5, max_weight=1.5, damping=1e-3,
        utility_weighted_enabled=False,
        utility_rank_min=0.75, utility_rank_max=1.25):
    """Return detached B-loss weights selected by a sparse pose-consistency test.

    The selection is intentionally non-differentiable.  It validates only
    near-GT mutual matches, then strengthens their original GT positives; it
    never promotes an off-diagonal match to a new pseudo-positive.
    """
    if logits.ndim != 2 or logits.shape[0] != logits.shape[1]:
        raise ValueError('PVGR logits must be square')
    count = logits.shape[0]
    if points0.shape != (count, 2) or points1.shape != (count, 2):
        raise ValueError('PVGR points must have shape [number_of_matches, 2]')
    if grid_size < 1 or min_grid_support < 1:
        raise ValueError('PVGR grid size and minimum support must be positive')
    if max_anchors < min_anchors or min_anchors < 5:
        raise ValueError('PVGR requires max_anchors >= min_anchors >= 5')
    if candidates_per_grid < 1 or max_recovery_points < 1:
        raise ValueError('PVGR candidate counts must be positive')
    if match_tolerance < 0 or loss_strength < 0 or max_weight < 1 or damping <= 0:
        raise ValueError('PVGR settings are outside their valid ranges')
    if utility_rank_min < 0 or utility_rank_max < utility_rank_min:
        raise ValueError('PVGR utility rank range must be nonnegative and ordered')

    zero = logits.sum() * 0.0
    metrics = {
        'pvgr_anchor_count': zero.detach(),
        'pvgr_weak_grid_count': zero.detach(),
        'pvgr_candidate_count': zero.detach(),
        'pvgr_selected_count': zero.detach(),
        'pvgr_mean_pose_improvement': zero.detach(),
        'pvgr_max_weight': zero.detach(),
        'pvgr_utility_factor_std': zero.detach(),
    }
    if count < min_anchors:
        return None, metrics

    with torch.no_grad():
        confidence = _dual_softmax_log_confidence(logits).exp().detach()
        cell_ids0 = _pvgr_cell_ids(points0.detach(), image_size0, grid_size)
        cell_ids1 = _pvgr_cell_ids(points1.detach(), image_size1, grid_size)
        weak0, _ = _pvgr_recovery_scores(confidence, cell_ids0, grid_size, min_grid_support)
        weak1, _ = _pvgr_recovery_scores(confidence, cell_ids1, grid_size, min_grid_support)
        weak_pair_score = torch.sqrt(weak0[cell_ids0] * weak1[cell_ids1])
        weak_pair = weak_pair_score > 0

        row_choice = logits.detach().argmax(dim=1)
        col_choice = logits.detach().argmax(dim=0)
        indices = torch.arange(count, device=logits.device)
        mutual = col_choice[row_choice] == indices
        target_distance = torch.linalg.vector_norm(
            points1[row_choice].float() - points1.float(), dim=1
        )
        reliable = mutual & (target_distance <= match_tolerance)

        anchor_indices = _pvgr_diverse_anchors(
            confidence, reliable & ~weak_pair, cell_ids0, cell_ids1, max_anchors
        )
        metrics['pvgr_anchor_count'] = zero.new_tensor(float(len(anchor_indices))).detach()
        weak_grids = ((weak0 > 0).sum() + (weak1 > 0).sum()) * 0.5
        metrics['pvgr_weak_grid_count'] = weak_grids.detach()
        if len(anchor_indices) < min_anchors:
            return None, metrics

        candidate_indices = []
        for cell in range(grid_size * grid_size):
            local = torch.where(reliable & weak_pair & (cell_ids0 == cell))[0]
            if local.numel():
                ranking = local[torch.argsort(confidence[local], descending=True)]
                candidate_indices.extend(ranking[:candidates_per_grid].tolist())
        metrics['pvgr_candidate_count'] = zero.new_tensor(float(len(candidate_indices))).detach()
        if not candidate_indices:
            return None, metrics

        anchor_tensor = torch.as_tensor(anchor_indices, device=logits.device, dtype=torch.long)
        candidate_tensor = torch.as_tensor(candidate_indices, device=logits.device, dtype=torch.long)
        predicted_targets_anchor = row_choice[anchor_tensor]
        predicted_targets_candidate = row_choice[candidate_tensor]
        common_geometry = {
            'intrinsics0': geometry['intrinsics0'],
            'intrinsics1': geometry['intrinsics1'],
            'pose01': geometry['pose01'],
            'point_stride': geometry.get('point_stride', 1),
            'bbox0': geometry.get('bbox0'),
            'bbox1': geometry.get('bbox1'),
        }
        anchor_jacobians = pose_jacobians_from_correspondences(
            points0[anchor_tensor], points1[predicted_targets_anchor], **common_geometry
        )
        anchor_residuals = epipolar_residuals_from_correspondences(
            points0[anchor_tensor], points1[predicted_targets_anchor], **common_geometry
        )
        candidate_jacobians = pose_jacobians_from_correspondences(
            points0[candidate_tensor], points1[predicted_targets_candidate], **common_geometry
        )
        candidate_residuals = epipolar_residuals_from_correspondences(
            points0[candidate_tensor], points1[predicted_targets_candidate], **common_geometry
        )
        if (anchor_jacobians is None or anchor_residuals is None
                or candidate_jacobians is None or candidate_residuals is None):
            return None, metrics

        dtype = anchor_jacobians.dtype
        eye = torch.eye(5, device=logits.device, dtype=dtype)
        information = anchor_jacobians.t() @ anchor_jacobians + damping * eye
        vector = anchor_jacobians.t() @ anchor_residuals.to(dtype)

        def pose_deviation(matrix, rhs):
            return torch.linalg.vector_norm(-torch.linalg.solve(matrix, rhs))

        try:
            current_error = pose_deviation(information, vector)
        except RuntimeError:
            return None, metrics

        selected_positions, improvements, utilities = [], [], []
        used0, used1 = set(), set()
        available = set(range(len(candidate_indices)))
        for _ in range(max_recovery_points):
            best_position, best_utility, best_state = None, 0.0, None
            for position in available:
                index = candidate_indices[position]
                cell0, cell1 = int(cell_ids0[index]), int(cell_ids1[index])
                if cell0 in used0 or cell1 in used1:
                    continue
                jacobian = candidate_jacobians[position]
                residual = candidate_residuals[position].to(dtype)
                next_information = information + torch.outer(jacobian, jacobian)
                next_vector = vector + jacobian * residual
                try:
                    next_error = pose_deviation(next_information, next_vector)
                except RuntimeError:
                    continue
                if not torch.isfinite(next_error) or next_error >= current_error:
                    continue
                sign, next_logdet = torch.linalg.slogdet(next_information)
                _, current_logdet = torch.linalg.slogdet(information)
                if sign <= 0:
                    continue
                improvement = current_error - next_error
                utility = improvement * (next_logdet - current_logdet).clamp_min(0.0)
                value = float(utility)
                if value > best_utility:
                    best_position = position
                    best_utility = value
                    best_state = (
                        next_information, next_vector, next_error, improvement,
                        utility, cell0, cell1,
                    )
            if best_position is None:
                break
            information, vector, current_error, improvement, utility, cell0, cell1 = best_state
            selected_positions.append(best_position)
            improvements.append(improvement)
            utilities.append(utility)
            used0.add(cell0)
            used1.add(cell1)
            available.remove(best_position)

        if not selected_positions:
            return None, metrics
        selected_tensor = candidate_tensor[torch.as_tensor(
            selected_positions, device=logits.device, dtype=torch.long
        )]
        raw_weights = torch.ones_like(confidence)
        # Weakness decides eligibility and pose validation decides selection.
        # Original PVGR uses the fixed boost exactly as before.  G-U changes
        # only the distribution of that boost among already-selected GT pairs;
        # ranking avoids dependence on camera/depth-specific utility scales.
        if utility_weighted_enabled:
            utility_count = len(utilities)
            if utility_count == 1:
                utility_factors = confidence.new_ones(1)
            else:
                utility_values = torch.stack(utilities).to(dtype=confidence.dtype)
                order = torch.argsort(utility_values)
                ranks = torch.empty(utility_count, device=logits.device, dtype=confidence.dtype)
                ranks[order] = torch.arange(utility_count, device=logits.device, dtype=confidence.dtype)
                utility_factors = utility_rank_min + (
                    utility_rank_max - utility_rank_min
                ) * ranks / float(utility_count - 1)
            raw_weights[selected_tensor] = torch.clamp(
                1.0 + loss_strength * utility_factors,
                max=max_weight,
            )
            utility_factor_std = utility_factors.std(unbiased=False).detach()
        else:
            raw_weights[selected_tensor] = min(1.0 + loss_strength, max_weight)
            utility_factor_std = zero.detach()
        weights = (raw_weights / raw_weights.mean().clamp_min(torch.finfo(dtype).eps)).detach()
        metrics.update({
            'pvgr_selected_count': zero.new_tensor(float(len(selected_positions))).detach(),
            'pvgr_mean_pose_improvement': torch.stack(improvements).mean().detach(),
            'pvgr_max_weight': weights.max().detach(),
            'pvgr_utility_factor_std': utility_factor_std,
        })
        return weights, metrics


def geometric_descriptor_loss_from_logits(logits, jacobians, damping=1e-3):
    """D-optimal geometry loss, with weights learned from descriptor logits.

    ``softmax(log P_ii)`` exactly equals ``P_ii / sum_j P_jj`` and is more
    numerically stable than forming tiny Dual-Softmax probabilities first.
    """
    if logits.ndim != 2 or logits.shape[0] != logits.shape[1]:
        raise ValueError('logits must be a square matrix')
    if jacobians is None or jacobians.ndim != 2 or jacobians.shape != (logits.shape[0], 5):
        raise ValueError('jacobians must have shape [number_of_matches, 5]')
    if damping <= 0:
        raise ValueError('damping must be positive')

    zero = logits.sum() * 0.0
    if logits.shape[0] < 5:
        return zero, {
            'geo_desc_logdet': zero.detach(),
            'geo_desc_min_eigenvalue': zero.detach(),
            'geo_desc_condition_number': zero.detach(),
            'geo_desc_effective_matches': zero.detach(),
            'geo_desc_max_weight': zero.detach(),
            'geo_desc_valid_correspondences': zero.detach(),
        }

    logits = logits.float()
    jacobians = jacobians.to(device=logits.device, dtype=logits.dtype)
    log_confidence = (
        F.log_softmax(logits, dim=-2).diagonal()
        + F.log_softmax(logits, dim=-1).diagonal()
    )
    # D's learned signal: descriptor confidence only; no detector score.
    weights = F.softmax(log_confidence, dim=0)
    information = torch.einsum('n,ni,nj->ij', weights, jacobians, jacobians)
    information = information + damping * torch.eye(5, device=logits.device, dtype=logits.dtype)
    sign, logdet = torch.linalg.slogdet(information)
    if sign.detach().item() <= 0:
        return zero, {
            'geo_desc_logdet': zero.detach(),
            'geo_desc_min_eigenvalue': zero.detach(),
            'geo_desc_condition_number': zero.detach(),
            'geo_desc_effective_matches': zero.detach(),
            'geo_desc_max_weight': zero.detach(),
            'geo_desc_valid_correspondences': logits.new_tensor(float(logits.shape[0])).detach(),
        }

    with torch.no_grad():
        eigenvalues = torch.linalg.eigvalsh(information.detach())
        min_eigenvalue = eigenvalues[0]
        condition_number = eigenvalues[-1] / min_eigenvalue.clamp_min(torch.finfo(logits.dtype).eps)
        entropy = -(weights.detach() * weights.detach().clamp_min(torch.finfo(logits.dtype).tiny).log()).sum()
    return -logdet, {
        'geo_desc_logdet': logdet.detach(),
        'geo_desc_min_eigenvalue': min_eigenvalue.detach(),
        'geo_desc_condition_number': condition_number.detach(),
        'geo_desc_effective_matches': entropy.exp().detach(),
        'geo_desc_max_weight': weights.detach().max(),
        'geo_desc_valid_correspondences': logits.new_tensor(float(logits.shape[0])).detach(),
    }


def geometric_complementarity_scores(jacobians, damping=1e-3,
                                     priority_min=0.5, priority_max=2.0):
    """Return detached D-optimal leverage scores for GT correspondences.

    The score ``J_i F^-1 J_i^T`` is the marginal log-determinant gain of a
    correspondence under an initially uniform information matrix ``F``.  It
    is used only to *route negative gradients* in method E; it never creates a
    positive-confidence loss or a gradient through the GT geometry.
    """
    if jacobians is None:
        return None
    if jacobians.ndim != 2 or jacobians.shape[-1] != 5:
        raise ValueError('jacobians must have shape [number_of_matches, 5]')
    if damping <= 0:
        raise ValueError('damping must be positive')
    if priority_min <= 0 or priority_max < priority_min:
        raise ValueError('priority range must be positive and ordered')

    count = jacobians.shape[0]
    if not count:
        return jacobians.new_zeros((0,)).detach()
    jacobians = jacobians.float()
    information = torch.einsum('ni,nj->ij', jacobians, jacobians) / count
    information = information + damping * torch.eye(
        5, device=jacobians.device, dtype=jacobians.dtype
    )
    solved = torch.linalg.solve(information, jacobians.t()).t()
    scores = (jacobians * solved).sum(dim=1)
    scores = scores / scores.mean().clamp_min(torch.finfo(scores.dtype).eps)
    # This bounds how much geometry alone can favour any correspondence.  The
    # hard-negative-gradient-weighted normalization in the custom backward
    # pass preserves the transferable gradient mass before the usual cap.
    return scores.clamp(priority_min, priority_max).detach()


class _RedistributeEasyNegativeGradient(torch.autograd.Function):
    """Keep logits unchanged while moving easy-negative gradient mass to hard ones.

    The redistribution is deliberately global within one correspondence matrix.
    This avoids a second loss or a separate matcher objective: the incoming
    gradient is the exact gradient of the focal Dual-Softmax objective.  Only
    positive off-diagonal gradients (the gradients that push a negative down)
    participate in the mass transfer.
    """

    @staticmethod
    def forward(ctx, logits, easy_negative_mask, max_scale, geometry_scores=None):
        if geometry_scores is None:
            geometry_scores = logits.new_empty((0,))
        ctx.save_for_backward(easy_negative_mask, geometry_scores)
        ctx.max_scale = float(max_scale)
        return logits

    @staticmethod
    def backward(ctx, grad_output):
        easy_negative_mask, geometry_scores = ctx.saved_tensors
        gradient = grad_output.clone()
        hard_negative_mask = ~easy_negative_mask
        hard_negative_mask.diagonal().fill_(False)

        # Off-diagonal focal Dual-Softmax gradients are normally nonnegative:
        # decreasing their logits reduces loss. Preserve any unexpected
        # nonpositive entries rather than redistributing them.
        easy_mass = gradient[easy_negative_mask].clamp_min(0).sum()
        hard_values = gradient[hard_negative_mask]
        hard_mass = hard_values.clamp_min(0).sum()
        positive_hard = hard_values > 0
        if hard_values.numel():
            if geometry_scores.numel():
                # A negative (i, j) competes with GT positives i and j in the
                # row and column Dual-Softmax normalizers.  Its receiver
                # priority therefore averages their detached geometric value.
                priority_matrix = 0.5 * (
                    geometry_scores[:, None] + geometry_scores[None, :]
                )
                priorities = priority_matrix[hard_negative_mask]
                positive_values = hard_values.clamp_min(0)
                weighted_mean = (
                    (positive_values * priorities).sum()
                    / hard_mass.clamp_min(1e-12)
                )
                priorities = priorities / weighted_mean.clamp_min(1e-12)
            else:
                priorities = torch.ones_like(hard_values)
            scale = (1.0 + easy_mass / hard_mass.clamp_min(1e-12) * priorities)
            scale = scale.clamp(min=1.0, max=ctx.max_scale)
            hard_values = torch.where(positive_hard, hard_values * scale, hard_values)
            gradient[hard_negative_mask] = hard_values
        gradient[easy_negative_mask] = 0
        return gradient, None, None, None


def focal_dual_softmax_with_gradient_gates(
        cosine_similarity, inv_temp=20.0, positive_cap_enabled=False,
        positive_cap=0.8, negative_gradient_gate_enabled=False,
        negative_gradient_floor=-0.25,
        negative_gradient_redistribution_enabled=False,
        negative_gradient_redistribution_max_scale=4.0, return_metrics=False,
        return_logits=False, negative_gradient_geometry_scores=None,
        spatial_confidence_balance_enabled=False,
        spatial_confidence_balance_points0=None,
        spatial_confidence_balance_points1=None,
        spatial_confidence_balance_image_size0=None,
        spatial_confidence_balance_image_size1=None,
        spatial_confidence_balance_grid_size=8,
        correspondence_weights=None):
    """Focal Dual-Softmax with an optional positive cap and negative gate.

    The forward similarity of every negative is unchanged.  An already-easy
    negative can either be detached (the prior C-drop ablation) or have its
    direct gradient redistributed to difficult negatives.  Both variants keep
    the standard Dual-Softmax inference matcher unchanged.
    """
    if cosine_similarity.ndim != 2 or cosine_similarity.shape[0] != cosine_similarity.shape[1]:
        raise ValueError('Dual-Softmax similarity must be square')
    if inv_temp <= 0:
        raise ValueError('inv_temp must be positive')
    if not -1.0 <= positive_cap <= 1.0:
        raise ValueError('positive_cap must be a cosine value in [-1, 1]')
    if not -1.0 <= negative_gradient_floor <= 1.0:
        raise ValueError('negative_gradient_floor must be a cosine value in [-1, 1]')
    if negative_gradient_gate_enabled and negative_gradient_redistribution_enabled:
        raise ValueError('use either negative-gradient dropping or redistribution, not both')
    if negative_gradient_redistribution_max_scale < 1.0:
        raise ValueError('negative_gradient_redistribution_max_scale must be at least one')
    if negative_gradient_geometry_scores is not None:
        if not negative_gradient_redistribution_enabled:
            raise ValueError('geometric priorities require negative-gradient redistribution')
        if (negative_gradient_geometry_scores.ndim != 1
                or negative_gradient_geometry_scores.shape[0] != cosine_similarity.shape[0]):
            raise ValueError('geometric priorities must have shape [number_of_matches]')
        if not torch.isfinite(negative_gradient_geometry_scores).all():
            raise ValueError('geometric priorities must be finite')
        negative_gradient_geometry_scores = negative_gradient_geometry_scores.detach()
    if spatial_confidence_balance_grid_size < 1:
        raise ValueError('spatial_confidence_balance_grid_size must be at least one')

    count = cosine_similarity.shape[0]
    logits = cosine_similarity * inv_temp
    zero = logits.sum() * 0.0
    if not count:
        metrics = {
            'positive_cap_active_fraction': zero.detach(),
            'negative_gradient_gate_inactive_fraction': zero.detach(),
            'negative_gradient_redistribution_enabled': zero.detach(),
            'spatial_confidence_balance_enabled': zero.detach(),
            'spatial_confidence_weight_std': zero.detach(),
            'spatial_confidence_weight_max': zero.detach(),
        }
        if return_metrics:
            return (zero, metrics, logits) if return_logits else (zero, metrics)
        return zero

    raw = cosine_similarity.detach()
    cap_active = raw.diagonal() >= positive_cap
    if positive_cap_enabled:
        logits = _cap_positive_logits(logits, positive_cap, inv_temp)

    easy_negative_mask = None
    if (negative_gradient_gate_enabled or negative_gradient_redistribution_enabled) and count > 1:
        # ``where`` preserves the negative values in the forward pass, but
        # removes their direct gradient. The diagonal must never be treated as
        # a negative, even if an initially weak positive is below the floor.
        easy_negative_mask = raw <= negative_gradient_floor
        easy_negative_mask = easy_negative_mask.diagonal_scatter(
            torch.zeros(count, dtype=torch.bool, device=raw.device)
        )
        with torch.no_grad():
            inactive_fraction = easy_negative_mask.float().mean() * count / (count - 1)
        if negative_gradient_gate_enabled:
            logits = torch.where(easy_negative_mask, logits.detach(), logits)
        else:
            logits = _RedistributeEasyNegativeGradient.apply(
                logits, easy_negative_mask, negative_gradient_redistribution_max_scale,
                negative_gradient_geometry_scores,
            )
    else:
        inactive_fraction = zero.detach()

    if correspondence_weights is not None and spatial_confidence_balance_enabled:
        raise ValueError('use either external correspondence weights or spatial confidence balancing')
    if spatial_confidence_balance_enabled:
        correspondence_weights, spatial_confidence_metrics = spatial_confidence_balance_weights(
            logits,
            spatial_confidence_balance_points0,
            spatial_confidence_balance_points1,
            spatial_confidence_balance_image_size0,
            spatial_confidence_balance_image_size1,
            grid_size=spatial_confidence_balance_grid_size,
        )
    else:
        spatial_confidence_metrics = {
            'spatial_confidence_balance_enabled': zero.detach(),
            'spatial_confidence_weight_std': zero.detach(),
            'spatial_confidence_weight_max': zero.detach(),
        }
    loss = dual_softmax_loss_from_similarity(logits, correspondence_weights)
    metrics = {
        'positive_cap_active_fraction': (
            cap_active.float().mean().detach() if positive_cap_enabled else zero.detach()
        ),
        'negative_gradient_gate_inactive_fraction': inactive_fraction.detach(),
        'negative_gradient_redistribution_enabled': logits.new_tensor(
            float(negative_gradient_redistribution_enabled)
        ).detach(),
    }
    metrics.update(spatial_confidence_metrics)
    if return_metrics:
        return (loss, metrics, logits) if return_logits else (loss, metrics)
    return loss


def circle_loss_from_similarity(cosine_similarity, margin=0.25, gamma=80.0):
    """Bidirectional pair-wise Circle Loss for ordered GT correspondences.

    The diagonal is the GT positive set and all off-diagonal entries are the
    negatives. This implements Eq. (6) of Sun et al., CVPR 2020 in both
    matching directions. The self-paced alpha weights are detached, as
    assumed by the paper's gradient derivation.
    """
    if cosine_similarity.ndim != 2 or cosine_similarity.shape[0] != cosine_similarity.shape[1]:
        raise ValueError('Circle Loss similarity must be square')
    if not 0 <= margin < 1 or gamma <= 0:
        raise ValueError('Circle Loss requires margin in [0, 1) and positive gamma')
    count = cosine_similarity.shape[0]
    if count <= 1:
        return cosine_similarity.sum() * 0.0

    scores = cosine_similarity.float()
    positive = scores.diagonal()
    negative_mask = ~torch.eye(count, dtype=torch.bool, device=scores.device)
    row_negatives = scores.masked_select(negative_mask).reshape(count, count - 1)
    col_negatives = scores.t().masked_select(negative_mask).reshape(count, count - 1)
    alpha_positive = (1.0 + margin - positive).clamp_min(0).detach()
    positive_logits = -gamma * alpha_positive * (positive - (1.0 - margin))

    def directional_loss(negatives):
        alpha_negative = (negatives + margin).clamp_min(0).detach()
        negative_logits = gamma * alpha_negative * (negatives - margin)
        return F.softplus(positive_logits + torch.logsumexp(negative_logits, dim=1)).mean()

    return 0.5 * (directional_loss(row_negatives) + directional_loss(col_negatives))


class DescriptorLoss(nn.Module):
    """A: focal Dual-Softmax; B: pair-wise Circle Loss. Orphan loss is shared."""

    def __init__(self, inv_temp=20, descriptor_loss_weight=5.0, heatmap_weight=1.0,
                 lambda_orphan=0.0, margin=0.1, beta=20.0, num_candidate_patches=8,
                 num_hard_patches=2, patch_size=8.0, min_patch_points=10,
                 margin_confusion=0.1, descriptor_loss_mode='focal_dual_softmax',
                 circle_margin=0.25, circle_gamma=80.0,
                 positive_cap_enabled=False, positive_cap=0.8,
                 negative_gradient_gate_enabled=False, negative_gradient_floor=-0.25,
                 negative_gradient_redistribution_enabled=False,
                 negative_gradient_redistribution_max_scale=4.0,
                 geo_negative_redistribution_enabled=False,
                 geo_negative_damping=1e-3,
                 geo_negative_priority_min=0.5, geo_negative_priority_max=2.0,
                 geo_desc_enabled=False, geo_desc_weight=0.0,
                 geo_desc_damping=1e-3,
                 spatial_confidence_balance_enabled=False,
                 spatial_confidence_balance_grid_size=8,
                 pvgr_enabled=False, pvgr_grid_size=8,
                 pvgr_min_grid_support=4, pvgr_max_anchors=32,
                 pvgr_min_anchors=8, pvgr_candidates_per_grid=2,
                 pvgr_max_recovery_points=8, pvgr_match_tolerance=1.5,
                 pvgr_loss_strength=0.5, pvgr_max_weight=1.5,
                 pvgr_damping=1e-3, pvgr_warmup_epochs=2,
                 pvgr_utility_weighted_enabled=False,
                 pvgr_utility_rank_min=0.75, pvgr_utility_rank_max=1.25):
        super().__init__()
        if descriptor_loss_mode not in {'focal_dual_softmax', 'circle'}:
            raise ValueError('descriptor_loss_mode must be focal_dual_softmax or circle')
        if inv_temp <= 0 or descriptor_loss_weight < 0:
            raise ValueError('inv_temp must be positive and descriptor_loss_weight nonnegative')
        if not 0 <= circle_margin < 1 or circle_gamma <= 0:
            raise ValueError('circle_margin must be in [0, 1) and circle_gamma positive')
        if not -1.0 <= positive_cap <= 1.0:
            raise ValueError('positive_cap must be in [-1, 1]')
        if not -1.0 <= negative_gradient_floor <= 1.0:
            raise ValueError('negative_gradient_floor must be in [-1, 1]')
        if (negative_gradient_gate_enabled
                and (negative_gradient_redistribution_enabled
                     or geo_negative_redistribution_enabled)):
            raise ValueError('negative-gradient dropping and redistribution are mutually exclusive')
        if negative_gradient_redistribution_enabled and geo_negative_redistribution_enabled:
            raise ValueError('ordinary and geometry-guided redistribution are mutually exclusive')
        if geo_negative_redistribution_enabled and descriptor_loss_mode != 'focal_dual_softmax':
            raise ValueError('geometry-guided redistribution requires focal_dual_softmax mode')
        if negative_gradient_redistribution_max_scale < 1.0:
            raise ValueError('negative_gradient_redistribution_max_scale must be at least one')
        if geo_negative_damping <= 0:
            raise ValueError('geo_negative_damping must be positive')
        if geo_negative_priority_min <= 0 or geo_negative_priority_max < geo_negative_priority_min:
            raise ValueError('geo-negative priority range must be positive and ordered')
        if geo_desc_enabled and geo_negative_redistribution_enabled:
            raise ValueError('D confidence allocation and E redistribution are mutually exclusive')
        if geo_desc_weight < 0:
            raise ValueError('geo_desc_weight must be nonnegative')
        if geo_desc_damping <= 0:
            raise ValueError('geo_desc_damping must be positive')
        if (spatial_confidence_balance_enabled
                and descriptor_loss_mode != 'focal_dual_softmax'):
            raise ValueError('spatial confidence balancing requires focal_dual_softmax mode')
        if spatial_confidence_balance_grid_size < 1:
            raise ValueError('spatial_confidence_balance_grid_size must be at least one')
        if pvgr_enabled and descriptor_loss_mode != 'focal_dual_softmax':
            raise ValueError('PVGR requires focal_dual_softmax mode')
        if pvgr_enabled and spatial_confidence_balance_enabled:
            raise ValueError('PVGR and spatial confidence balancing are mutually exclusive')
        if pvgr_grid_size < 1 or pvgr_min_grid_support < 1:
            raise ValueError('PVGR grid size and minimum support must be positive')
        if pvgr_max_anchors < pvgr_min_anchors or pvgr_min_anchors < 5:
            raise ValueError('PVGR requires max_anchors >= min_anchors >= 5')
        if pvgr_candidates_per_grid < 1 or pvgr_max_recovery_points < 1:
            raise ValueError('PVGR candidate counts must be positive')
        if (pvgr_match_tolerance < 0 or pvgr_loss_strength < 0
                or pvgr_max_weight < 1 or pvgr_damping <= 0 or pvgr_warmup_epochs < 0):
            raise ValueError('PVGR settings are outside their valid ranges')
        if pvgr_utility_rank_min < 0 or pvgr_utility_rank_max < pvgr_utility_rank_min:
            raise ValueError('PVGR utility rank range must be nonnegative and ordered')
        self.inv_temp = inv_temp
        self.descriptor_loss_weight = descriptor_loss_weight
        self.heatmap_weight = heatmap_weight
        self.lambda_orphan = lambda_orphan
        self.margin = margin
        self.beta = beta
        self.num_candidate_patches = num_candidate_patches
        self.num_hard_patches = num_hard_patches
        self.patch_size = patch_size
        self.min_patch_points = min_patch_points
        self.margin_confusion = margin_confusion
        self.descriptor_loss_mode = descriptor_loss_mode
        self.circle_margin = circle_margin
        self.circle_gamma = circle_gamma
        self.positive_cap_enabled = positive_cap_enabled
        self.positive_cap = positive_cap
        self.negative_gradient_gate_enabled = negative_gradient_gate_enabled
        self.negative_gradient_floor = negative_gradient_floor
        self.negative_gradient_redistribution_enabled = negative_gradient_redistribution_enabled
        self.negative_gradient_redistribution_max_scale = negative_gradient_redistribution_max_scale
        self.geo_negative_redistribution_enabled = geo_negative_redistribution_enabled
        self.geo_negative_damping = geo_negative_damping
        self.geo_negative_priority_min = geo_negative_priority_min
        self.geo_negative_priority_max = geo_negative_priority_max
        self.geo_desc_enabled = geo_desc_enabled
        self.geo_desc_weight = geo_desc_weight
        self.geo_desc_damping = geo_desc_damping
        self.spatial_confidence_balance_enabled = spatial_confidence_balance_enabled
        self.spatial_confidence_balance_grid_size = spatial_confidence_balance_grid_size
        self.pvgr_enabled = pvgr_enabled
        self.pvgr_grid_size = pvgr_grid_size
        self.pvgr_min_grid_support = pvgr_min_grid_support
        self.pvgr_max_anchors = pvgr_max_anchors
        self.pvgr_min_anchors = pvgr_min_anchors
        self.pvgr_candidates_per_grid = pvgr_candidates_per_grid
        self.pvgr_max_recovery_points = pvgr_max_recovery_points
        self.pvgr_match_tolerance = pvgr_match_tolerance
        self.pvgr_loss_strength = pvgr_loss_strength
        self.pvgr_max_weight = pvgr_max_weight
        self.pvgr_damping = pvgr_damping
        self.pvgr_warmup_epochs = pvgr_warmup_epochs
        self.pvgr_utility_weighted_enabled = pvgr_utility_weighted_enabled
        self.pvgr_utility_rank_min = pvgr_utility_rank_min
        self.pvgr_utility_rank_max = pvgr_utility_rank_max

    def forward(self, m1, m2, h1, h2, pts1, pts2, return_metrics=False,
                geometry=None, geo_desc_weight=None,
                spatial_size0=None, spatial_size1=None, pvgr_active=True):
        if m1.size() != m2.size() or m1.dim() != 2:
            raise RuntimeError('Error: descriptor matrices must have matching 2D shapes')
        normalized_m1 = F.normalize(m1, dim=-1)
        normalized_m2 = F.normalize(m2, dim=-1)
        cosine_similarity = normalized_m1 @ normalized_m2.t()
        active_geo_desc_weight = self.geo_desc_weight if geo_desc_weight is None else geo_desc_weight
        needs_jacobians = (
            self.geo_negative_redistribution_enabled
            or (self.geo_desc_enabled and active_geo_desc_weight > 0)
        )
        jacobians = None
        if needs_jacobians:
            if geometry is None:
                raise ValueError('geometry is required for geometry-guided descriptor training')
            jacobians = pose_jacobians_from_correspondences(
                pts1, pts2, geometry['intrinsics0'], geometry['intrinsics1'],
                geometry['pose01'], point_stride=geometry.get('point_stride', 1),
                bbox0=geometry.get('bbox0'), bbox1=geometry.get('bbox1'),
            )

        zero_similarity = cosine_similarity.sum() * 0.0
        if self.geo_negative_redistribution_enabled:
            geometry_scores = geometric_complementarity_scores(
                jacobians, damping=self.geo_negative_damping,
                priority_min=self.geo_negative_priority_min,
                priority_max=self.geo_negative_priority_max,
            )
            if geometry_scores is None:
                geo_negative_metrics = {
                    'geo_negative_redistribution_enabled': cosine_similarity.new_ones(()).detach(),
                    'geo_negative_geometry_available': zero_similarity.detach(),
                    'geo_negative_priority_max': zero_similarity.detach(),
                }
            else:
                geo_negative_metrics = {
                    'geo_negative_redistribution_enabled': cosine_similarity.new_ones(()).detach(),
                    'geo_negative_geometry_available': cosine_similarity.new_ones(()).detach(),
                    'geo_negative_priority_max': geometry_scores.max().detach(),
                }
        else:
            geometry_scores = None
            geo_negative_metrics = {
                'geo_negative_redistribution_enabled': zero_similarity.detach(),
                'geo_negative_geometry_available': zero_similarity.detach(),
                'geo_negative_priority_max': zero_similarity.detach(),
            }
        pvgr_weights = None
        pvgr_metrics = {
            'pvgr_anchor_count': zero_similarity.detach(),
            'pvgr_weak_grid_count': zero_similarity.detach(),
            'pvgr_candidate_count': zero_similarity.detach(),
            'pvgr_selected_count': zero_similarity.detach(),
            'pvgr_mean_pose_improvement': zero_similarity.detach(),
            'pvgr_max_weight': zero_similarity.detach(),
            'pvgr_utility_factor_std': zero_similarity.detach(),
        }
        if self.pvgr_enabled and pvgr_active:
            if geometry is None:
                raise ValueError('geometry is required for PVGR')
            pvgr_logits = cosine_similarity * self.inv_temp
            if self.positive_cap_enabled:
                pvgr_logits = _cap_positive_logits(
                    pvgr_logits, self.positive_cap, self.inv_temp
                )
            pvgr_weights, pvgr_metrics = pose_validated_grid_recovery_weights(
                pvgr_logits, pts1, pts2, spatial_size0, spatial_size1, geometry,
                grid_size=self.pvgr_grid_size,
                min_grid_support=self.pvgr_min_grid_support,
                max_anchors=self.pvgr_max_anchors,
                min_anchors=self.pvgr_min_anchors,
                candidates_per_grid=self.pvgr_candidates_per_grid,
                max_recovery_points=self.pvgr_max_recovery_points,
                match_tolerance=self.pvgr_match_tolerance,
                loss_strength=self.pvgr_loss_strength,
                max_weight=self.pvgr_max_weight,
                damping=self.pvgr_damping,
                utility_weighted_enabled=self.pvgr_utility_weighted_enabled,
                utility_rank_min=self.pvgr_utility_rank_min,
                utility_rank_max=self.pvgr_utility_rank_max,
            )
        if self.descriptor_loss_mode == 'focal_dual_softmax':
            descriptor_base, gate_metrics, geometry_logits = focal_dual_softmax_with_gradient_gates(
                cosine_similarity,
                inv_temp=self.inv_temp,
                positive_cap_enabled=self.positive_cap_enabled,
                positive_cap=self.positive_cap,
                negative_gradient_gate_enabled=self.negative_gradient_gate_enabled,
                negative_gradient_floor=self.negative_gradient_floor,
                negative_gradient_redistribution_enabled=(
                    self.negative_gradient_redistribution_enabled
                    or self.geo_negative_redistribution_enabled
                ),
                negative_gradient_redistribution_max_scale=self.negative_gradient_redistribution_max_scale,
                negative_gradient_geometry_scores=geometry_scores,
                spatial_confidence_balance_enabled=self.spatial_confidence_balance_enabled,
                spatial_confidence_balance_points0=pts1,
                spatial_confidence_balance_points1=pts2,
                spatial_confidence_balance_image_size0=spatial_size0,
                spatial_confidence_balance_image_size1=spatial_size1,
                spatial_confidence_balance_grid_size=self.spatial_confidence_balance_grid_size,
                correspondence_weights=pvgr_weights,
                return_metrics=True,
                return_logits=True,
            )
            descriptor_metric_name = 'loss_dual_softmax'
        else:
            descriptor_base = circle_loss_from_similarity(
                cosine_similarity, margin=self.circle_margin, gamma=self.circle_gamma
            )
            descriptor_metric_name = 'loss_circle'
            gate_metrics = {
                'positive_cap_active_fraction': cosine_similarity.new_zeros(()),
                'negative_gradient_gate_inactive_fraction': cosine_similarity.new_zeros(()),
                'negative_gradient_redistribution_enabled': cosine_similarity.new_zeros(()),
                'spatial_confidence_balance_enabled': cosine_similarity.new_zeros(()),
                'spatial_confidence_weight_std': cosine_similarity.new_zeros(()),
                'spatial_confidence_weight_max': cosine_similarity.new_zeros(()),
            }
            geometry_logits = None
        descriptor_loss = self.descriptor_loss_weight * descriptor_base
        # The auxiliary orphan objective remains identical in A/B/C.  It is
        # intentionally not gated so this ablation isolates the main
        # Focal Dual-Softmax gradient change.
        scaled_similarity = cosine_similarity * self.inv_temp

        if self.lambda_orphan > 0:
            patches = generate_candidate_patches(
                pts2, self.num_candidate_patches, self.patch_size, self.min_patch_points
            )
            orphan_loss, _, _, _, _, _, orphan_details = compute_hard_patch_orphan_loss(
                scaled_similarity, patches, self.num_hard_patches, self.margin_confusion,
                self.margin, self.beta, return_metrics=True, return_details=True
            )
        else:
            orphan_loss = scaled_similarity.sum() * 0.0
            orphan_details = {
                'active_orphan_fraction': scaled_similarity.new_zeros(()),
                'mean_positive_minus_orphan': scaled_similarity.new_zeros(()),
            }

        loss_h1, acc1 = heatmap_loss(h1, pts1)
        loss_h2, acc2 = heatmap_loss(h2, pts2)
        loss_h = (loss_h1 + loss_h2) * 0.5 * self.heatmap_weight
        zero = descriptor_loss * 0.0
        if self.geo_desc_enabled and active_geo_desc_weight > 0:
            if self.descriptor_loss_mode != 'focal_dual_softmax':
                raise ValueError('geometric descriptor loss requires focal_dual_softmax mode')
            if jacobians is None:
                geo_desc_loss, geo_desc_metrics = zero, {
                    'geo_desc_logdet': zero.detach(),
                    'geo_desc_min_eigenvalue': zero.detach(),
                    'geo_desc_condition_number': zero.detach(),
                    'geo_desc_effective_matches': zero.detach(),
                    'geo_desc_max_weight': zero.detach(),
                    'geo_desc_valid_correspondences': zero.detach(),
                }
            else:
                geo_desc_loss, geo_desc_metrics = geometric_descriptor_loss_from_logits(
                    geometry_logits, jacobians, damping=self.geo_desc_damping
                )
        else:
            geo_desc_loss, geo_desc_metrics = zero, {
                'geo_desc_logdet': zero.detach(),
                'geo_desc_min_eigenvalue': zero.detach(),
                'geo_desc_condition_number': zero.detach(),
                'geo_desc_effective_matches': zero.detach(),
                'geo_desc_max_weight': zero.detach(),
                'geo_desc_valid_correspondences': zero.detach(),
            }
        metrics = {
            descriptor_metric_name: descriptor_loss.detach(),
            'loss_orphan': orphan_loss.detach(),
            'loss_geo_desc': geo_desc_loss.detach(),
            'geo_desc_weight': zero.new_tensor(float(active_geo_desc_weight)).detach(),
            'active_orphan_fraction': orphan_details['active_orphan_fraction'].detach(),
            'mean_positive_minus_orphan': orphan_details['mean_positive_minus_orphan'].detach(),
        }
        metrics.update(gate_metrics)
        metrics.update(geo_negative_metrics)
        metrics.update(geo_desc_metrics)
        metrics.update(pvgr_metrics)
        if return_metrics:
            return (descriptor_loss + self.lambda_orphan * orphan_loss
                    + active_geo_desc_weight * geo_desc_loss), loss_h, 0.5 * (acc1 + acc2), metrics
        return descriptor_loss, loss_h, 0.5 * (acc1 + acc2)


def dual_softmax_loss(X, Y, temp=1, normalize=False):
    if X.size() != Y.size() or X.dim() != 2 or Y.dim() != 2:
        raise RuntimeError('Error: X and Y shapes must match and be 2D matrices')
    if normalize:
        X = X / X.norm(dim=-1, keepdim=True)
        Y = Y / Y.norm(dim=-1, keepdim=True)
    return dual_softmax_loss_from_similarity((X @ Y.t()) * temp)


def heatmap_loss(kpts, pts):
    _, height, width = kpts.shape
    with torch.no_grad():
        labels = torch.zeros((1, height, width), dtype=torch.long, device=kpts.device)
        labels[:, pts[:, 1].long(), pts[:, 0].long()] = 1
    scores = kpts.reshape(-1)
    labels = labels.reshape(-1)
    bce_loss = F.binary_cross_entropy(scores, labels.float(), reduction='none')
    focal_loss = 0.25 * (1.0 - torch.exp(-bce_loss)).pow(2) * bce_loss
    with torch.no_grad():
        predictions = scores > 0.5
        tp = ((predictions == 1) & (labels == 1)).sum().item()
        fp = ((predictions == 1) & (labels == 0)).sum().item()
        precision = tp / (tp + fp) if tp + fp else 0.0
    return focal_loss.mean(), precision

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


def dual_softmax_loss_from_similarity(dist_mat):
    """Original focal Dual-Softmax objective, evaluated in log space."""
    if dist_mat.numel() == 0:
        return dist_mat.sum() * 0.0
    log_conf = (F.log_softmax(dist_mat.float(), dim=-2).diagonal()
                + F.log_softmax(dist_mat.float(), dim=-1).diagonal())
    positive_confidence = log_conf.exp()
    return (-0.25 * (1.0 - positive_confidence).pow(2) * log_conf).mean()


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
        return_logits=False, negative_gradient_geometry_scores=None):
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

    count = cosine_similarity.shape[0]
    logits = cosine_similarity * inv_temp
    zero = logits.sum() * 0.0
    if not count:
        metrics = {
            'positive_cap_active_fraction': zero.detach(),
            'negative_gradient_gate_inactive_fraction': zero.detach(),
            'negative_gradient_redistribution_enabled': zero.detach(),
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

    loss = dual_softmax_loss_from_similarity(logits)
    metrics = {
        'positive_cap_active_fraction': (
            cap_active.float().mean().detach() if positive_cap_enabled else zero.detach()
        ),
        'negative_gradient_gate_inactive_fraction': inactive_fraction.detach(),
        'negative_gradient_redistribution_enabled': logits.new_tensor(
            float(negative_gradient_redistribution_enabled)
        ).detach(),
    }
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
                 geo_desc_damping=1e-3):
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

    def forward(self, m1, m2, h1, h2, pts1, pts2, return_metrics=False,
                geometry=None, geo_desc_weight=None):
        if m1.size() != m2.size() or m1.dim() != 2:
            raise RuntimeError('Error: descriptor matrices must have matching 2D shapes')
        normalized_m1 = F.normalize(m1, dim=-1)
        normalized_m2 = F.normalize(m2, dim=-1)
        cosine_similarity = normalized_m1 @ normalized_m2.t()
        active_geo_desc_weight = self.geo_desc_weight if geo_desc_weight is None else geo_desc_weight
        needs_geometry = (
            self.geo_negative_redistribution_enabled
            or (self.geo_desc_enabled and active_geo_desc_weight > 0)
        )
        jacobians = None
        if needs_geometry:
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

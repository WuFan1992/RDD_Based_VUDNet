"""Training-only depth-aligned grayscale patch appearance, independent of descriptors."""
import torch
import torch.nn.functional as F


def _sample(image, xy):
    h, w = image.shape[-2:]
    grid = xy / xy.new_tensor([max(w - 1, 1), max(h - 1, 1)]) * 2 - 1
    return F.grid_sample(image[None].float(), grid[None, None],
                         align_corners=True).flatten()


@torch.no_grad()
def aligned_patch_q(image0, image1, centers, params, radius=4, min_fraction=0.6,
                    min_variance=1e-4, chunk_size=256):
    from src.dataset.utils import warp, EmptyTensorError
    # Coordinates and warp parameters are in preprocessed image pixels.
    images = [im.float().mean(0, keepdim=True) for im in (image0, image1)]
    params = {k: v.float() if torch.is_tensor(v) and v.is_floating_point() else v
              for k, v in params.items()}
    axis = torch.arange(-radius, radius + 1, device=centers.device).float()
    yy, xx = torch.meshgrid(axis, axis, indexing='ij')
    offsets = torch.stack([xx.flatten(), yy.flatten()], -1)
    size = len(offsets)
    q = centers.new_zeros(len(centers), dtype=torch.float32)
    valid = torch.zeros(len(centers), dtype=torch.bool, device=centers.device)
    for start in range(0, len(centers), chunk_size):
        points = (centers[start:start + chunk_size, None].float() + offsets).reshape(-1, 2)
        count = len(points) // size
        try:
            src, dst, ids, _ = warp(points, params)
        except EmptyTensorError:
            continue
        inside = torch.ones(len(ids), dtype=torch.bool, device=ids.device)
        for xy, im in zip((src, dst), images):
            h, w = im.shape[-2:]
            inside &= torch.isfinite(xy).all(-1) & (xy[:, 0] >= 0) & (xy[:, 0] <= w-1) & (xy[:, 1] >= 0) & (xy[:, 1] <= h-1)
        src, dst, ids = src[inside], dst[inside], ids[inside]
        if not len(ids):
            continue
        a = points.new_zeros(count * size)
        b = torch.zeros_like(a)
        mask = torch.zeros_like(a)
        a[ids], b[ids], mask[ids] = _sample(images[0], src), _sample(images[1], dst), 1
        a, b, mask = [v.reshape(count, size) for v in (a, b, mask)]
        n = mask.sum(-1).clamp_min(1)
        a = (a - a.sum(-1, keepdim=True) / n[:, None]) * mask
        b = (b - b.sum(-1, keepdim=True) / n[:, None]) * mask
        va, vb = a.square().sum(-1) / n, b.square().sum(-1) / n
        good = (n >= max(3, size * min_fraction)) & (va >= min_variance) & (vb >= min_variance)
        corr = (a*b).sum(-1) / (n * (va*vb).sqrt()).clamp_min(1e-12)
        q[start:start+count] = ((1-corr)/2).clamp(0, 1)
        valid[start:start+count] = good & torch.isfinite(corr)
    return q, valid


def positive_caps(count, device, mode, fixed, easy, hard, q=None, valid=None, seed=0):
    caps = torch.full((count,), fixed, device=device, dtype=torch.float32)
    if mode == 'shuffled':
        if q is None or valid is None or q.shape != caps.shape or valid.shape != caps.shape:
            raise ValueError('shuffled cap requires one q and validity flag per GT pair')
        valid = valid.to(device=device, dtype=torch.bool) & torch.isfinite(q.to(device))
        values = q.detach().to(device)[valid].clamp(0, 1)
        generator = torch.Generator(device='cpu').manual_seed(int(seed))
        order = torch.randperm(len(values), generator=generator).to(device)
        caps[valid] = easy - (easy-hard) * values[order]
    return caps.detach()


def _off_diagonal_max(similarity, dim):
    """Maximum similarity per row/column after excluding the GT diagonal."""
    if similarity.ndim != 2 or similarity.shape[0] != similarity.shape[1]:
        raise ValueError('similarity must be a square matrix')
    count = similarity.shape[0]
    if count == 0:
        return similarity.new_empty((0,)), similarity.new_zeros((0,), dtype=torch.bool)
    if count == 1:
        # There is no negative candidate.  The caller uses a cap of one, which
        # leaves the only positive logit unchanged.
        return similarity.new_ones((1,)), similarity.new_zeros((1,), dtype=torch.bool)
    diagonal = torch.eye(count, dtype=torch.bool, device=similarity.device)
    return similarity.masked_fill(diagonal, -torch.inf).amax(dim=dim), similarity.new_ones((count,), dtype=torch.bool)


@torch.no_grad()
def flexible_positive_caps(normalized_m1, normalized_m2, mode, margin,
                           cap_min=-1.0, cap_max=1.0):
    """Build detached per-match caps from current hard descriptor negatives.

    ``flex_cross`` uses the strongest wrong cross-view candidate in the
    Dual-Softmax row or column.  ``flex_4way`` additionally includes the
    strongest same-image candidate in image A and image B.  Inputs must be
    L2-normalized descriptors ordered so that ground-truth matches lie on the
    diagonal.  Returned caps are deliberately detached: a saturated positive
    must not regain gradient by increasing the hard-negative threshold.
    """
    if mode not in {'flex_cross', 'flex_4way'}:
        raise ValueError('mode must be flex_cross or flex_4way')
    if normalized_m1.shape != normalized_m2.shape or normalized_m1.ndim != 2:
        raise ValueError('descriptor matrices must have matching 2D shapes')
    if margin < 0 or not (-1.0 <= cap_min <= cap_max <= 1.0):
        raise ValueError('flex margin must be nonnegative and caps must be in [-1, 1]')

    # Threshold mining is intentionally in float32 cosine space, rather than
    # in temperature-scaled logits or autocast precision.
    m1 = normalized_m1.detach().float()
    m2 = normalized_m2.detach().float()
    cross = m1 @ m2.t()
    cross_row, valid = _off_diagonal_max(cross, dim=1)  # a_i against b_j, j != i
    cross_col, _ = _off_diagonal_max(cross, dim=0)      # a_j against b_i, j != i
    hard_negative = torch.maximum(cross_row, cross_col)
    details = {
        'cross_row': cross_row,
        'cross_col': cross_col,
        'same_a': None,
        'same_b': None,
        'valid': valid,
    }

    if mode == 'flex_4way':
        same_a, _ = _off_diagonal_max(m1 @ m1.t(), dim=1)  # a_i against a_k
        same_b, _ = _off_diagonal_max(m2 @ m2.t(), dim=1)  # b_i against b_l
        hard_negative = torch.maximum(hard_negative, torch.maximum(same_a, same_b))
        details.update(same_a=same_a, same_b=same_b)

    # A one-pair batch has no negative candidate and must reduce to the
    # original objective, regardless of configured min/max bounds.
    caps = (hard_negative + margin).clamp(cap_min, cap_max)
    caps = torch.where(valid, caps, torch.ones_like(caps))
    details['hard_negative'] = hard_negative
    return caps.detach(), details


def cap_positive_logits(logits, caps, inv_temp):
    # GT pairs are diagonal because the caller gathers both descriptors in GT order.
    # where deliberately selects the constant branch at equality (zero gradient).
    positive = logits.diagonal()
    limit = caps.to(logits) * inv_temp
    capped = torch.where(positive < limit, positive, limit)
    return logits.diagonal_scatter(capped)

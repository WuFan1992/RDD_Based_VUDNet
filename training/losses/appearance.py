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


def cap_positive_logits(logits, caps, inv_temp):
    # GT pairs are diagonal because the caller gathers both descriptors in GT order.
    # where deliberately selects the constant branch at equality (zero gradient).
    positive = logits.diagonal()
    limit = caps.to(logits) * inv_temp
    capped = torch.where(positive < limit, positive, limit)
    return logits.diagonal_scatter(capped)

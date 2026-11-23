import torch
import torch.nn.functional as F

from training.losses.appearance import flexible_positive_caps, positive_caps, cap_positive_logits
from torch import nn


def generate_candidate_patches(points_B, num_candidate_patches, patch_size, min_patch_points):
    """Generate square patches and return correspondence indices inside each patch."""
    if points_B.ndim != 2 or points_B.shape[-1] != 2 or points_B.numel() == 0:
        return []
    if num_candidate_patches <= 0 or patch_size <= 0:
        return []

    points = points_B.float()
    min_xy = points.min(dim=0).values
    max_xy = points.max(dim=0).values
    patch_size = float(patch_size)
    lower = min_xy
    upper = torch.maximum(min_xy, max_xy - patch_size)
    patches = []
    for _ in range(num_candidate_patches):
        top_left = lower + torch.rand(2, device=points.device) * (upper - lower)
        inside = (
            (points[:, 0] >= top_left[0])
            & (points[:, 0] < top_left[0] + patch_size)
            & (points[:, 1] >= top_left[1])
            & (points[:, 1] < top_left[1] + patch_size)
        )
        removed_indices = torch.where(inside)[0]
        if removed_indices.numel() >= min_patch_points:
            patches.append(removed_indices)
    return patches


def _valid_removed_indices(similarity, removed_indices):
    indices = torch.as_tensor(removed_indices, dtype=torch.long, device=similarity.device).flatten()
    indices = indices[(indices >= 0) & (indices < similarity.shape[0])]
    return torch.unique(indices)


def _remaining_indices(similarity, removed_indices):
    removed = _valid_removed_indices(similarity, removed_indices)
    keep = torch.ones(similarity.shape[1], dtype=torch.bool, device=similarity.device)
    keep[removed[removed < keep.numel()]] = False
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
    scored = [
        (compute_patch_confusion_score(similarity, patch, margin_confusion, beta).detach(), patch)
        for patch in candidate_patches
    ]
    scored.sort(key=lambda item: item[0].item(), reverse=True)
    return [patch for _, patch in scored[:num_hard_patches]]


def compute_orphan_loss(similarity, removed_indices, margin, beta):
    removed, remaining = _remaining_indices(similarity, removed_indices)
    if removed.numel() == 0 or remaining.numel() == 0 or beta <= 0:
        return similarity.new_zeros(())
    positive = similarity[remaining, remaining]
    orphan = torch.logsumexp(beta * similarity[removed][:, remaining], dim=0) / beta
    return F.relu(margin + orphan - positive).mean()


def compute_hard_patch_orphan_loss(
    similarity, candidate_patches, num_hard_patches, margin_confusion, margin, beta,
    return_metrics=False, return_details=False,
):
    hard_patches = select_hard_patches(
        similarity.detach(), candidate_patches, num_hard_patches, margin_confusion, beta
    )
    if not hard_patches:
        zero = similarity.sum() * 0.0
        result = zero, similarity.new_zeros(()), similarity.new_zeros(()), similarity.new_zeros(()), similarity.new_zeros(()), similarity.new_zeros(())
        details = {
            'active_orphan_fraction': similarity.new_zeros(()),
            'mean_positive_minus_orphan': similarity.new_zeros(()),
            'valid_patch_count': similarity.new_tensor(float(len(candidate_patches))),
            'hard_patch_count': similarity.new_zeros(()),
        }
        if return_details:
            return result + (details,)
        return result if return_metrics else zero

    losses = [compute_orphan_loss(similarity, patch, margin, beta) for patch in hard_patches]
    valid_losses = [loss for loss in losses if loss is not None]
    if not valid_losses:
        zero = similarity.sum() * 0.0
        result = zero, similarity.new_zeros(()), similarity.new_zeros(()), similarity.new_zeros(()), similarity.new_zeros(()), similarity.new_zeros(())
        details = {
            'active_orphan_fraction': similarity.new_zeros(()),
            'mean_positive_minus_orphan': similarity.new_zeros(()),
            'valid_patch_count': similarity.new_tensor(float(len(candidate_patches))),
            'hard_patch_count': similarity.new_tensor(float(len(hard_patches))),
        }
        if return_details:
            return result + (details,)
        return result if return_metrics else zero
    orphan_loss = torch.stack(valid_losses).mean()
    scores = torch.stack([
        compute_patch_confusion_score(similarity.detach(), patch, margin_confusion, beta)
        for patch in hard_patches
    ])
    metric_values = []
    active_values = []
    gap_values = []
    detached_similarity = similarity.detach()
    for patch in hard_patches:
        removed, remaining = _remaining_indices(detached_similarity, patch)
        if removed.numel() and remaining.numel():
            positive = detached_similarity[remaining, remaining]
            orphan = torch.logsumexp(beta * detached_similarity[removed][:, remaining], dim=0) / beta
            metric_values.append((positive.mean(), orphan.mean(), (orphan > positive).float().mean()))
            active_values.append((margin + orphan - positive > 0).float().mean())
            gap_values.append((positive - orphan).mean())
    if metric_values:
        metric_tensor = torch.stack([torch.stack(values) for values in metric_values])
        mean_positive, mean_orphan, ratio = metric_tensor.mean(dim=0)
    else:
        mean_positive = mean_orphan = ratio = similarity.new_zeros(())
    result = orphan_loss, scores.mean(), scores.max(), mean_positive, mean_orphan, ratio
    details = {
        'active_orphan_fraction': torch.stack(active_values).mean() if active_values else similarity.new_zeros(()),
        'mean_positive_minus_orphan': torch.stack(gap_values).mean() if gap_values else similarity.new_zeros(()),
        'valid_patch_count': similarity.new_tensor(float(len(candidate_patches))),
        'hard_patch_count': similarity.new_tensor(float(len(hard_patches))),
    }
    if return_details:
        return result + (details,)
    return result if return_metrics else orphan_loss


class DescriptorLoss(nn.Module):
    def __init__(self, inv_temp=20, dual_softmax_weight=5, heatmap_weight=1,
                 lambda_orphan=0.0, margin=0.1, beta=20.0, num_candidate_patches=8,
                 num_hard_patches=2, patch_size=8.0, min_patch_points=10,
                 margin_confusion=0.1, cap_mode="original", fixed_cap=0.85,
                 cap_easy=0.95, cap_hard=0.75, cap_warmup_steps=0, cap_shuffle_seed=0,
                 flex_margin=0.05, flex_cap_min=-1.0, flex_cap_max=1.0,
                 focal_gradient_mode="coupled"):
        super().__init__()
        if cap_mode not in {'original', 'fixed', 'shuffled', 'flex_cross', 'flex_4way'}:
            raise ValueError('cap_mode must be original, fixed, shuffled, flex_cross or flex_4way')
        if not (-1 <= cap_hard < cap_easy <= 1) or not -1 <= fixed_cap <= 1:
            raise ValueError('caps must be cosine thresholds; hard < easy')
        if flex_margin < 0 or not (-1 <= flex_cap_min <= flex_cap_max <= 1):
            raise ValueError('flex margin must be nonnegative and flex caps must be in [-1, 1]')
        if focal_gradient_mode not in {'coupled', 'conserved'}:
            raise ValueError('focal_gradient_mode must be coupled or conserved')
        if inv_temp <= 0 or cap_warmup_steps < 0:
            raise ValueError('inv_temp must be positive and warmup nonnegative')
        self.cap_mode = cap_mode
        self.fixed_cap, self.cap_easy, self.cap_hard = fixed_cap, cap_easy, cap_hard
        self.cap_warmup_steps, self.cap_shuffle_seed = cap_warmup_steps, cap_shuffle_seed
        self.flex_margin = flex_margin
        self.flex_cap_min, self.flex_cap_max = flex_cap_min, flex_cap_max
        self.focal_gradient_mode = focal_gradient_mode
        self.inv_temp = inv_temp
        self.dual_softmax_weight = dual_softmax_weight
        self.heatmap_weight = heatmap_weight
        self.lambda_orphan = lambda_orphan
        self.margin = margin
        self.beta = beta
        self.num_candidate_patches = num_candidate_patches
        self.num_hard_patches = num_hard_patches
        self.patch_size = patch_size
        self.min_patch_points = min_patch_points
        self.margin_confusion = margin_confusion
    
    def forward(self, m1, m2, h1, h2, pts1, pts2, return_metrics=False, q=None, q_valid=None, step=0, shuffle_offset=0):
        if m1.size() != m2.size() or m1.dim() != 2:
            raise RuntimeError('Error: descriptor matrices must have matching 2D shapes')
        normalized_m1 = F.normalize(m1, dim=-1)
        normalized_m2 = F.normalize(m2, dim=-1)
        similarity = (normalized_m1 @ normalized_m2.t()) * self.inv_temp
        cap_metrics = {}
        ds_similarity = similarity
        cap_active = torch.zeros(len(m1), dtype=torch.bool, device=similarity.device)
        if self.cap_mode != 'original':
            flex_details = None
            if self.cap_mode in {'flex_cross', 'flex_4way'}:
                caps, flex_details = flexible_positive_caps(
                    normalized_m1, normalized_m2, self.cap_mode, self.flex_margin,
                    self.flex_cap_min, self.flex_cap_max)
            else:
                caps = positive_caps(len(m1), similarity.device, self.cap_mode,
                                     self.fixed_cap, self.cap_easy, self.cap_hard,
                                     q, q_valid, self.cap_shuffle_seed + int(shuffle_offset))
            progress = min(1.0, max(0.0, float(step) / self.cap_warmup_steps)) if self.cap_warmup_steps else 1.0
            caps = 1.0 + progress * (caps - 1.0)
            ds_similarity = cap_positive_logits(similarity, caps, self.inv_temp)
            with torch.no_grad():
                raw = similarity.detach().float() / self.inv_temp
                pos = raw.diagonal()
                cap_active = pos >= caps
                # Keep only the metrics needed for the A/B/B-flex comparison.
                # The detailed q/gap diagnostics were for the earlier
                # appearance/shuffle experiment and made every run noisy.
                cap_metrics = {
                    'cap_mean': caps.mean(),
                    'cap_active_fraction': cap_active.float().mean(),
                }
                if len(pos) > 1:
                    ids = torch.arange(len(pos), device=raw.device)
                    row_top = raw.topk(2, dim=1)
                    col_top = raw.topk(2, dim=0)
                    row = torch.where(row_top.indices[:, 0] == ids, row_top.values[:, 1], row_top.values[:, 0])
                    col = torch.where(col_top.indices[0] == ids, col_top.values[1], col_top.values[0])
                    cap_metrics['hard_negative_cosine'] = torch.maximum(row, col).mean()
                if flex_details is not None:
                    cap_metrics.update(
                        flex_hard_negative=flex_details['hard_negative'].mean(),
                    )
                    if flex_details['same_a'] is not None:
                        cap_metrics.update(
                            flex_same_a_negative=flex_details['same_a'].mean(),
                            flex_same_b_negative=flex_details['same_b'].mean(),
                        )
        if self.focal_gradient_mode == 'conserved':
            loss_base, conserved_metrics = conserved_focal_dual_softmax_loss(
                ds_similarity, cap_active=cap_active, return_metrics=True
            )
            cap_metrics.update(conserved_metrics)
        else:
            loss_base = dual_softmax_loss_from_similarity(ds_similarity)
        loss_ds = loss_base * self.dual_softmax_weight
        if self.lambda_orphan > 0:
            candidate_patches = generate_candidate_patches(
                pts2, self.num_candidate_patches, self.patch_size, self.min_patch_points
            )
            orphan_loss, confusion, max_confusion, mean_positive, mean_orphan, ratio, orphan_details = compute_hard_patch_orphan_loss(
                similarity, candidate_patches, self.num_hard_patches, self.margin_confusion,
                self.margin, self.beta, return_metrics=True, return_details=True
            )
        else:
            orphan_loss = similarity.sum() * 0.0
            confusion = max_confusion = mean_positive = mean_orphan = ratio = similarity.new_zeros(())
            orphan_details = {
                'active_orphan_fraction': similarity.new_zeros(()),
                'mean_positive_minus_orphan': similarity.new_zeros(()),
                'valid_patch_count': similarity.new_zeros(()),
                'hard_patch_count': similarity.new_zeros(()),
            }
                    
        loss_h1, acc1 = heatmap_loss(h1, pts1)
        loss_h2, acc2 = heatmap_loss(h2, pts2)
        loss_h = (loss_h1 + loss_h2) / 2 * self.heatmap_weight
        
        acc_kp = 0.5 * (acc1 + acc2)
        
        metrics = {
            'loss_dual_softmax': loss_ds.detach(),
            'loss_orphan': orphan_loss.detach(),
            'active_orphan_fraction': orphan_details['active_orphan_fraction'].detach(),
            'mean_positive_minus_orphan': orphan_details['mean_positive_minus_orphan'].detach(),
        }
        metrics.update(cap_metrics)
        if return_metrics:
            return loss_ds + self.lambda_orphan * orphan_loss, loss_h, acc_kp, metrics
        return loss_ds, loss_h, acc_kp


def dual_softmax_loss_from_similarity(dist_mat):
    # Same focal dual-softmax objective, evaluated in log space for AMP stability.
    if dist_mat.numel() == 0:
        return dist_mat.sum() * 0.0
    log_conf = (F.log_softmax(dist_mat.float(), dim=-2).diagonal()
                + F.log_softmax(dist_mat.float(), dim=-1).diagonal())
    pos_conf = log_conf.exp()
    alpha = 0.25
    gamma = 2
    return (-alpha * torch.pow(1 - pos_conf, gamma) * log_conf).mean()


def _gradient_scale(values, scale):
    """Keep ``values`` in the forward pass and multiply only its gradient."""
    return values.detach() + scale.detach().to(values) * (values - values.detach())


def conserved_focal_dual_softmax_loss(dist_mat, cap_active=None, return_metrics=False):
    """Dual-Softmax with focal-gated positive/negative gradient conservation.

    The forward value is exactly the existing focal Dual-Softmax loss.  In its
    backward pass, each row and column of the underlying CE has its positive
    logit gradient multiplied by ``eta=(1-p)^gamma`` and every negative logit
    gradient multiplied by ``2-eta``.  Their L1 gradient mass therefore equals
    that of the unmodulated CE.  A cap-active pair forces ``eta=0``: it receives
    no direct positive attraction and its negative competitors receive twice
    the base CE gradient in that direction.
    """
    if dist_mat.numel() == 0:
        zero = dist_mat.sum() * 0.0
        metrics = {
            'conserved_focal_gate_mean': zero.detach(),
            'positive_gradient_scale_mean': zero.detach(),
            'negative_gradient_scale_mean': zero.detach(),
        }
        return (zero, metrics) if return_metrics else zero
    if dist_mat.ndim != 2 or dist_mat.shape[0] != dist_mat.shape[1]:
        raise ValueError('Dual-Softmax similarity must be square')

    # Existing focal confidence, evaluated in float32 as in the baseline loss.
    logits = dist_mat.float()
    log_row = F.log_softmax(logits, dim=-1).diagonal()
    log_col = F.log_softmax(logits, dim=-2).diagonal()
    positive_confidence = (log_row + log_col).exp()
    focal_gate = torch.pow((1 - positive_confidence).clamp_min(0), 2).detach()
    if cap_active is None:
        cap_active = torch.zeros_like(focal_gate, dtype=torch.bool)
    cap_active = cap_active.to(device=logits.device, dtype=torch.bool)
    if cap_active.shape != focal_gate.shape:
        raise ValueError('cap_active must contain one flag per GT pair')
    positive_scale = torch.where(cap_active, torch.zeros_like(focal_gate), focal_gate)
    negative_scale = 2.0 - positive_scale

    count = logits.shape[0]
    # Row CE: i is positive at (i, i); all entries (i, j!=i) are negatives.
    row_scale = negative_scale[:, None].expand(count, count).clone()
    row_scale.diagonal().copy_(positive_scale)
    # Column CE: i is positive at (i, i); all entries (j!=i, i) are negatives.
    col_scale = negative_scale[None, :].expand(count, count).clone()
    col_scale.diagonal().copy_(positive_scale)
    row_logits = _gradient_scale(logits, row_scale)
    col_logits = _gradient_scale(logits, col_scale)
    alpha = 0.25
    surrogate = -alpha * (
        F.log_softmax(row_logits, dim=-1).diagonal()
        + F.log_softmax(col_logits, dim=-2).diagonal()
    ).mean()

    # Preserve the focal loss value for comparable logging/checkpoints, while
    # taking gradients only from the conserved directional surrogate.
    focal_value = dual_softmax_loss_from_similarity(logits)
    loss = focal_value.detach() + surrogate - surrogate.detach()
    metrics = {
        'conserved_focal_gate_mean': focal_gate.mean(),
        'positive_gradient_scale_mean': positive_scale.mean(),
        'negative_gradient_scale_mean': negative_scale.mean(),
    }
    return (loss, metrics) if return_metrics else loss

def dual_softmax_loss(X, Y, temp = 1, normalize = False):
    if X.size() != Y.size() or X.dim() != 2 or Y.dim() != 2:
        raise RuntimeError('Error: X and Y shapes must match and be 2D matrices')

    if normalize:
        X = X/X.norm(dim=-1,keepdim=True)
        Y = Y/Y.norm(dim=-1,keepdim=True)
    
    dist_mat = (X @ Y.t()) * temp

    return dual_softmax_loss_from_similarity(dist_mat)
    
def heatmap_loss(kpts, pts):
    C, H, W = kpts.shape

    with torch.no_grad():
        
        labels = torch.zeros((1, H, W), dtype=torch.long, device=kpts.device)
        labels[:, (pts[:,1]).long(), (pts[:,0]).long()] = 1
        
    kpts = kpts.view(-1)
    labels = labels.view(-1)
    
    BCE_loss = F.binary_cross_entropy(kpts, labels.float(), reduction='none')
    pt = torch.exp(-BCE_loss)
    F_loss = 0.25 * (1 - pt) ** 2* BCE_loss
    
    with torch.no_grad():
        predictions = (kpts > 0.5)
        true_positives = ((predictions == 1) & (labels == 1)).sum().item()
        false_positives = ((predictions == 1) & (labels == 0)).sum().item()

        # Calculate Precision
        precision = true_positives / (true_positives + false_positives) if (true_positives + false_positives) > 0 else 0
    
    return F_loss.mean(), precision

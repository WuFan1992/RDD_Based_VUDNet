"""Descriptor ranking on one-to-one GT candidates, with bounded GPU memory."""
import torch
import torch.nn.functional as F


@torch.no_grad()
def ranking_values(a, b, cap=0.85, block_size=512):
    if a.ndim != 2 or a.shape != b.shape or len(a) < 2:
        raise ValueError('Need at least two aligned GT descriptor pairs of equal shape')
    if block_size < 1 or not -1 <= cap <= 1:
        raise ValueError('Invalid block size or cosine cap')
    a, b = F.normalize(a.float(), dim=-1), F.normalize(b.float(), dim=-1)
    if not torch.isfinite(a).all() or not torch.isfinite(b).all():
        raise ValueError('Non-finite descriptor values')
    if (a.norm(dim=-1) == 0).any() or (b.norm(dim=-1) == 0).any():
        raise ValueError('Zero descriptor vectors')
    n = len(a)
    positive = (a*b).sum(-1)
    col_best = a.new_full((n,), -torch.inf)
    col_neg = col_best.clone()
    col_choice = torch.zeros(n, dtype=torch.long, device=a.device)
    row_choices, row_negs = [], []
    for start in range(0, n, block_size):
        stop = min(start+block_size, n)
        s = a[start:stop] @ b.T
        row_choices.append(s.argmax(1))
        best, choice = s.max(0)
        better = best > col_best  # first-index tie behavior matches torch.argmax
        col_choice = torch.where(better, choice+start, col_choice)
        col_best = torch.maximum(col_best, best)
        local = torch.arange(stop-start, device=a.device)
        s[local, local+start] = -torch.inf
        row_negs.append(s.max(1).values)
        col_neg = torch.maximum(col_neg, s.max(0).values)
    row_choice = torch.cat(row_choices)
    row_neg = torch.cat(row_negs)
    ids = torch.arange(n, device=a.device)
    row_ok, col_ok = row_choice == ids, col_choice == ids
    mutual = col_choice[row_choice] == ids
    values = dict(positive_cosine=positive, negative_row=row_neg, negative_col=col_neg,
                  hard_negative_cosine=torch.maximum(row_neg, col_neg),
                  gap_row=positive-row_neg, gap_col=positive-col_neg,
                  gap_min=positive-torch.maximum(row_neg, col_neg),
                  gap_min_positive=(positive > torch.maximum(row_neg, col_neg)).float(),
                  top1_row=row_ok.float(), top1_col=col_ok.float(),
                  mnn_correct=(row_ok & col_ok).float(), mnn_predicted=mutual.float(),
                  at_or_above_cap=(positive >= cap).float())
    return {k: v.cpu() for k, v in values.items()}


def summarize(values):
    result = {'num_points': len(values['positive_cosine'])}
    for name, v in values.items():
        v = v.float()
        result[name] = {'mean': v.mean().item()}
        if name.startswith('gap_') and name != 'gap_min_positive':
            for label, q in [('p10', .1), ('p50', .5), ('p90', .9)]:
                result[name][label] = torch.quantile(v, q).item()
    count = values['mnn_predicted'].sum().item()
    result['mnn_precision'] = (values['mnn_correct'].sum().item()/count) if count else None
    return result

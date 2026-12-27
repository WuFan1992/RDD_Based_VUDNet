# A/B/C: Capped Focal Dual-Softmax with negative-gradient variants

All three groups use the same focal Dual-Softmax descriptor objective,
orphan objective, model, data, optimizer, and seed.  They
differ only in the gradient treatment of the main Dual-Softmax similarity
matrix.

| Group | Config | Positive diagonal | Off-diagonal negative |
| --- | --- | --- | --- |
| A | `configs/descriptor_a_focal_dual_softmax.yaml` | Original focal Dual-Softmax | Original focal Dual-Softmax |
| B | `configs/descriptor_b_positive_cap.yaml` | Original fixed cap at cosine 0.8 | Original focal Dual-Softmax |
| C-drop | `configs/descriptor_c_positive_cap_negative_gate.yaml` | Same cap as B | Stop its direct Focal Dual-Softmax gradient at cosine <= -0.25 |
| C-R | `configs/descriptor_c_positive_cap_negative_redistribution.yaml` | Same cap as B | Redistribute its direct gradient to hard negatives |

For B and C, a positive with cosine similarity at least `POSITIVE_CAP=0.8`
uses the original cap behaviour: its forward logit is held at `0.8 * 20` and
it receives no further direct positive-attraction gradient.

For C-drop, each off-diagonal score whose raw cosine is at most
`NEGATIVE_GRADIENT_FLOOR=-0.25` keeps its original **forward** value in both
Dual-Softmax normalisers but is detached in the backward pass.  It therefore
does not create Circle Loss's inactive-negative constant-mass effect and does
not change the inference matcher.  The orphan loss is unchanged in A/B/C.

For C-R, the same easy negatives have zero direct gradient, but the incoming
Focal Dual-Softmax gradient mass removed from them is redistributed over the
remaining hard negatives in the same correspondence matrix, proportional to
their existing positive gradient.  The per-matrix amplification is limited to
`NEGATIVE_GRADIENT_REDISTRIBUTION_MAX_SCALE=4.0` for numerical stability.
The forward loss, its Dual-Softmax probabilities, and inference are unchanged.

The descriptor loss returns `positive_cap_active_fraction` and
`negative_gradient_gate_inactive_fraction` as diagnostic metrics. The training
module logs `positive_cap_active_fraction` when the cap is enabled; it does not
log the negative-gradient metric by default. The latter is also the source mass
fraction for C-R: if it is near zero, C-R is effectively B.

Run descriptor training with a common seed and otherwise identical command
line options:

```powershell
python -m training.train --config configs/descriptor_a_focal_dual_softmax.yaml --ckpt_save_path checkpoints/gated_ds/A/seed0 --seed 0
python -m training.train --config configs/descriptor_b_positive_cap.yaml --ckpt_save_path checkpoints/gated_ds/B/seed0 --seed 0
python -m training.train --config configs/descriptor_c_positive_cap_negative_gate.yaml --ckpt_save_path checkpoints/gated_ds/C/seed0 --seed 0
python -m training.train --config configs/descriptor_c_positive_cap_negative_redistribution.yaml --ckpt_save_path checkpoints/gated_ds/CR/seed0 --seed 0
```

For each group, choose the descriptor checkpoint by validation AUC@10, train
the detector from that checkpoint using the **same** config, choose the
detector checkpoint by AUC@10, then evaluate it with the same MegaDepth-1500
protocol.  Do not select a different matching threshold on MegaDepth-1500 for
C; threshold sweeps are diagnostic only.

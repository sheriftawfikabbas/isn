# Simple KPR Synthetic Data

This generator creates a deliberately simple weak-motif timing task for KPR:

```text
x_t = b_t + eta_t + d_t + epsilon * sum_i m(t - c_i)
```

Both classes contain the same weak motif shape, motif count, motif amplitude
range, total weak evidence budget, short motif decoys, and large
class-independent transient distractors. They differ only in motif timing:

- `y=1`: the weak motif repeats with valid close spacing.
- `y=0`: the same motif budget is split into two-motif clusters by reset gaps.

This is the cleanest synthetic version of the KPR claim: a K-step cascade should
accumulate through the positive train and drain between negative clusters.

Generate data:

```bash
python3 data-synthetic-kpr-simple/generate.py --out_dir data/synthetic_kpr_simple --seed 42
```

Quick training/testing smoke run:

```bash
python3 v17/synthetic_kpr_simple_no_kpr_ablation.py --smoke
```

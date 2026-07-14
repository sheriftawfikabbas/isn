# v17 ECG Benchmark

ECG benchmark runner using the v17 ISN implementation in `v17/isn.py`.

The v17 ISN adds max-token pooling, multiscale tokenization, channel attention,
temporal receptor readout, a residual CNN branch, and a learned KPR/direct
binding mixture gate while keeping the v16 benchmark CLI structure.

Run with:

```bash
python3 main.py \
  --models isn,cnn,lstm,gru,transformer \
  --balance_train \
  --epochs 30 \
  --mitdb_dir ../data/mitdb/ \
  --patience 10
```

# v17_ECG

ECG benchmark runner using the shared v17 ISN implementation from `v17/isn.py`.

This directory mirrors `v17/main.py` so the ECG task has the same `v17_*`
naming convention as the EEG, PPG, industrial vibration, Apnea, and EMG
benchmarks.

Run with:

```bash
python3 main.py \
  --models isn,cnn,lstm,gru,transformer \
  --balance_train \
  --epochs 30 \
  --mitdb_dir ../data/mitdb/ \
  --patience 10
```

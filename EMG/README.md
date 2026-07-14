# v17_EMG

EMG event-detection benchmark built in the style of `v17_EEG_seizure`, using
the shared ISN implementation from `v17/isn.py`.

## Scope

Use this for wearable EMG tasks such as muscle activation, fatigue, pathology, or binary gesture events
over multichannel EMG streams.

## Files

- `main.py`: benchmark runner with ISN, CNN, LSTM, GRU, Transformer, SVM, and RF.
- `signal_data.py`: windowed `NPZ` loading, NinaPro loading, and generic CSV-to-window helpers.
- `prepare_signal_npz.py`: one-time NinaPro zip/mat or CSV conversion into windowed `NPZ`.
- `job_gpu.sh`: example Slurm training launch.

## Expected NPZ Format

The runner accepts:

- `X`: windows shaped `[N, T, C]` or `[N, T]`
- `y`: binary labels shaped `[N]`, where nonzero is positive
- `groups` optional: subject/session/device ids for group-aware splitting

## Data Preparation

NinaPro DB1 zip files downloaded under `../data/emg/raw` can be prepared
directly:

```bash
python3 prepare_signal_npz.py \
  --input ../data/emg/raw \
  --out_npz ../data/emg/processed/emg_windows.npz \
  --format ninapro \
  --signal_cols emg_1,emg_2,emg_3,emg_4 \
  --window_size 512 \
  --stride_size 128 \
  --fs 1000
```

NinaPro labels use `restimulus > 0` as the positive event label, falling back
to `stimulus > 0` if needed. CSV inputs are still supported with `--format csv`;
they should contain one row per sample plus signal, label, and optional group
columns.

## Training

```bash
python3 main.py \
  --dataset_npz ../data/emg/processed/emg_windows.npz \
  --models isn,cnn,lstm,gru,transformer \
  --subject_split \
  --balance_train \
  --epochs 30 \
  --patience 10
```

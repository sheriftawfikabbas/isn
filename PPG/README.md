# v17_PPG

PPG event-detection benchmark built in the style of `v17_EEG_seizure`, using
the shared ISN implementation from `v17/isn.py`.

## Scope

Use this for wearable PPG tasks such as AF screening, artefact detection,
stress-event detection, or any binary event label over PPG-derived streams.

## Files

- `main.py`: benchmark runner with ISN, CNN, LSTM, GRU, Transformer, SVM, and RF.
- `signal_data.py`: windowed `NPZ` loading, PPG-DaLiA loading, and generic CSV-to-window helpers.
- `prepare_signal_npz.py`: one-time PPG-DaLiA zip/pkl or CSV conversion into windowed `NPZ`.
- `job_gpu.sh`: example Slurm training launch.

## Expected NPZ Format

The runner accepts:

- `X`: windows shaped `[N, T, C]` or `[N, T]`
- `y`: binary labels shaped `[N]`, where nonzero is positive
- `groups` optional: subject/session/device ids for group-aware splitting

## Data Preparation

PPG-DaLiA zip files downloaded under `../data/ppg/raw` can be prepared directly:

```bash
python3 prepare_signal_npz.py \
  --input ../data/ppg/raw \
  --out_npz ../data/ppg/processed/ppg_windows.npz \
  --format ppg_dalia \
  --signal_cols ppg,acc_x,acc_y,acc_z \
  --hr_threshold 100 \
  --window_size 512 \
  --stride_size 128 \
  --fs 64
```

PPG-DaLiA labels use heart rate from the dataset `label` array; windows are
positive when enough aligned samples are at least `--hr_threshold` bpm. CSV
inputs are still supported with `--format csv`; they should contain one row per
sample plus signal, label, and optional group columns.

## Training

```bash
python3 main.py \
  --dataset_npz ../data/ppg/processed/ppg_windows.npz \
  --models isn,cnn,lstm,gru,transformer \
  --subject_split \
  --balance_train \
  --epochs 30 \
  --patience 10
```

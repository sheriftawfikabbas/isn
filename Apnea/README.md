# v17_Apnea

Apnea event-detection benchmark built in the style of `v17_EEG_seizure`, using
the shared ISN implementation from `v17/isn.py`.

## Scope

Use this for wearable apnea or hypopnea detection from airflow, oximetry, respiratory effort, or
cardiorespiratory streams.

## Files

- `main.py`: benchmark runner with ISN, CNN, LSTM, GRU, Transformer, SVM, and RF.
- `signal_data.py`: windowed `NPZ` loading, Apnea-ECG loading, and generic CSV-to-window helpers.
- `prepare_signal_npz.py`: one-time Apnea-ECG or CSV conversion into windowed `NPZ`.
- `job_gpu.sh`: example Slurm training launch.
- `impulse_noise_runner.py`: sparse bipolar impulse-noise training sweep.
- `job_gpu_impulse_noise.sh`: Slurm launcher for the impulse-noise sweep.

## Expected NPZ Format

The runner accepts:

- `X`: windows shaped `[N, T, C]` or `[N, T]`
- `y`: binary labels shaped `[N]`, where nonzero is positive
- `groups` optional: subject/session/device ids for group-aware splitting

## Data Preparation

Download all available Apnea-ECG ECG records first:

```bash
python3 ../data/apnea/download_apnea_ecg.py --all_records
```

If the transfer stops partway through, rerun the same command; completed files
are skipped and missing files are resumed. Avoid `--include_resp` for this
ECG-only benchmark unless you explicitly want the respiration sidecar records.

The Apnea-ECG files downloaded under `../data/apnea/raw` can then be prepared
directly:

```bash
python3 prepare_signal_npz.py \
  --input ../data/apnea/raw \
  --out_npz ../data/apnea/processed/apnea_windows.npz \
  --format apnea_ecg \
  --signal_cols ecg \
  --window_size 3000 \
  --stride_size 500 \
  --min_positive_fraction 0.25 \
  --fs 100
```

The prep script uses only canonical record names such as `a01`, `b01`, and
`c01`; respiration/derived sidecars such as `a01r` and `a01er` are ignored.
Apnea labels use WFDB annotation symbol `A` as positive. CSV inputs are still
supported with `--format csv`; they should contain one row per sample plus
signal, label, and optional group columns.

## Training

```bash
python3 main.py \
  --dataset_npz ../data/apnea/processed/apnea_windows.npz \
  --models isn,cnn,lstm,gru,transformer \
  --subject_split \
  --balance_train \
  --epochs 30 \
  --patience 10
```

## Impulse-noise sweep

To test robustness to sparse ECG artifacts, run:

```bash
python3 impulse_noise_runner.py \
  --models isn,cnn,lstm,gru,transformer \
  --repeats 5 \
  --impulse-amplitude 5.0
```

The sweep shifts a configurable fraction of normalised training-signal points by
`+/- amplitude`. Validation and test windows remain unchanged. The default
probabilities range from `0` to `0.01`, corresponding to zero through one impulse
per 100 signal points.

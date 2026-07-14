# v17_IndustrialVibration

Industrial vibration fault-detection benchmark built in the style of `v17_EEG_seizure`, using
the shared ISN implementation from `v17/isn.py`.

## Scope

Use this for wearable industrial condition-monitoring tasks such as bearing faults, motor faults, pump faults,
or any binary event label over vibration, acoustic, current, or temperature streams.

## Files

- `main.py`: benchmark runner with ISN, CNN, LSTM, GRU, Transformer, SVM, and RF.
- `signal_data.py`: windowed `NPZ` loading, CWRU `.mat` loading, and generic CSV-to-window helpers.
- `prepare_signal_npz.py`: one-time CWRU `.mat` or CSV conversion into windowed `NPZ`.
- `job_gpu.sh`: example Slurm training launch.

## Expected NPZ Format

The runner accepts:

- `X`: windows shaped `[N, T, C]` or `[N, T]`
- `y`: binary labels shaped `[N]`, where nonzero is positive
- `groups` optional: subject/session/device ids for group-aware splitting

## Data Preparation

Download a larger CWRU subset than the downloader default before using this as
a benchmark. The tiny default subset is useful for smoke tests, but it is too
small for meaningful model comparison.

CWRU `.mat` inputs downloaded under `../data/industrial_vibration/raw` can be
prepared directly:

```bash
python3 prepare_signal_npz.py \
  --input ../data/industrial_vibration/raw \
  --out_npz ../data/industrial_vibration/processed/vibration_windows.npz \
  --format cwru_mat \
  --mat_channels DE,FE \
  --window_size 2048 \
  --stride_size 512 \
  --fs 12000
```

`--mat_channels` accepts `DE`, `FE`, `BA`, or comma-separated combinations.
The default CWRU label policy is `0=normal`, `1=inner race`, `2=ball`,
`3=outer race`. The runner exposes `fault`, `inner`, `ball`, and `outer`
one-vs-rest tasks.

CSV inputs are still supported with `--format csv`; they should contain one row
per sample plus signal, label, and optional group columns.

## Training

```bash
python3 main.py \
  --dataset_npz ../data/industrial_vibration/processed/vibration_windows.npz \
  --tasks fault \
  --models isn,cnn,lstm,gru,transformer \
  --subject_split \
  --balance_train \
  --epochs 30 \
  --patience 10
```

## Caveats

Do not use random window splits for CWRU results. The prepared NPZ contains many
overlapping windows from a much smaller number of source `.mat` recordings; a
random split puts near-duplicate windows from the same recording into train,
validation, and test. Use `--subject_split` so source files are disjoint.

The small downloader subset also has weak class support. In the current default
data, `inner` and `ball` each have only one positive source file, so they are
not valid source-disjoint generalisation tasks. Use the aggregate `fault` task
unless you have downloaded enough files for every fault subtype.

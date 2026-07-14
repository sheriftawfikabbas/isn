# v17_SpacecraftTelemetry

Spacecraft/server telemetry anomaly benchmark for NASA SMAP/MSL and Numenta
Anomaly Benchmark streams.

## Download

NASA SMAP/MSL uses Kaggle credentials:

```bash
python3 download_telemetry.py \
  --root_dir ../data/spacecraft_telemetry/raw \
  --kaggle nasa_smap_msl \
  --sources nab \
  --extract
```

For NAB only:

```bash
python3 download_telemetry.py \
  --root_dir ../data/spacecraft_telemetry/raw \
  --kaggle "" \
  --sources nab \
  --extract
```

## Prepare

```bash
python3 prepare_signal_npz.py \
  --input ../data/spacecraft_telemetry/raw \
  --out_npz ../data/spacecraft_telemetry/processed/spacecraft_telemetry_windows.npz \
  --format nasa_smap_msl \
  --split test \
  --window_size 128 \
  --stride_size 32 \
  --min_positive_fraction 0.01
```

For NAB instead of NASA SMAP/MSL:

```bash
python3 prepare_signal_npz.py \
  --input ../data/spacecraft_telemetry/raw \
  --out_npz ../data/spacecraft_telemetry/processed/nab_windows.npz \
  --format nab \
  --nab_subset realAWSCloudwatch \
  --window_size 128 \
  --stride_size 32 \
  --min_positive_fraction 0.01
```

## Train

```bash
python3 main.py \
  --dataset_npz ../data/spacecraft_telemetry/processed/spacecraft_telemetry_windows.npz \
  --tasks anomaly \
  --models isn,cnn,lstm,gru,transformer
```

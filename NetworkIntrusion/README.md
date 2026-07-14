# v17_NetworkIntrusion

Network intrusion anomaly benchmark for CIC-IDS2017, TON_IoT, UNSW-NB15, or
similar network-flow datasets.

## Download

```bash
python3 download_network_intrusion.py \
  --root_dir ../data/network_intrusion/raw \
  --sources cicids2017_ml_csv \
  --extract
```

If the CIC host returns an HTML page instead of the ZIP, use the Kaggle mirror:

```bash
python3 download_network_intrusion.py \
  --root_dir ../data/network_intrusion/raw \
  --sources "" \
  --kaggle cicids2017 \
  --extract
```

This works without the `kaggle` Python package if Kaggle API credentials are
configured in either environment variables:

```bash
export KAGGLE_USERNAME=your_username
export KAGGLE_KEY=your_api_key
```

or in `~/.kaggle/kaggle.json`.

For TON_IoT via Kaggle:

```bash
python3 download_network_intrusion.py \
  --root_dir ../data/network_intrusion/raw \
  --sources "" \
  --kaggle ton_iot_network \
  --extract
```

If an institutional source gives a temporary SharePoint/form URL, pass it with
`--url`.

## Prepare

```bash
python3 prepare_signal_npz.py \
  --input ../data/network_intrusion/raw/MachineLearningCVE \
  --out_npz ../data/network_intrusion/processed/network_intrusion_windows.npz \
  --format cicids2017 \
  --window_size 64 \
  --stride_size 16 \
  --min_positive_fraction 0.01
```

## Train

```bash
python3 main.py \
  --dataset_npz ../data/network_intrusion/processed/network_intrusion_windows.npz \
  --tasks anomaly \
  --models isn,cnn,lstm,gru,transformer
```

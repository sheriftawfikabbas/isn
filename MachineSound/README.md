# v17_MachineSound

Machine-sound anomaly benchmark for DCASE 2020 Task 2, MIMII, ToyADMOS, or
similar acoustic condition-monitoring data.

## Download

```bash
python3 download_dcase2020.py \
  --root_dir ../data/machine_sound/raw \
  --sets development \
  --machines fan,pump,valve \
  --extract
```

Use `--sets development,additional,evaluation` for the full DCASE 2020 Task 2
release. The Zenodo files are large.

## Prepare

Convert the extracted DCASE/MIMII-style WAV files to compact frame-level
features and write the windowed NPZ expected by `main.py`:

```bash
python3 prepare_signal_npz.py \
  --input ../data/machine_sound/raw/development \
  --out_npz ../data/machine_sound/processed/machine_sound_windows.npz \
  --format dcase_wav \
  --window_size 256 \
  --audio_frame_size 1024 \
  --audio_hop_size 512
```

## Train

```bash
python3 main.py \
  --dataset_npz ../data/machine_sound/processed/machine_sound_windows.npz \
  --tasks anomaly \
  --models isn,cnn,lstm,gru,transformer
```

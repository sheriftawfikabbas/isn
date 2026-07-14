# ISN — Immunological Synapse Network

Code for reproducing the results of the ISN paper.

The **Immunological Synapse Network (ISN)** is a biologically-inspired anomaly detection architecture for time-series signals. It models kinetic proofreading (KPR) — a signal-fidelity mechanism from immunology — as a differentiable deep-learning module. The core model is in [`model/isn.py`](model/isn.py).

## Repository structure

```
model/isn.py            # ISN model (ISNAnomalyNetBioSyn)
model/main.py           # canonical training harness (shared by all benchmarks)
model/noise_runner.py   # Gaussian-noise robustness experiments
model/ablation_runner.py
model/synthetic_kpr_simple_full_ablation.py   # KPR stress-test ablation
model/synthetic_kpr_simple_no_kpr_ablation.py
model/paper/            # LaTeX source, figures, references.bib

ECG/                    # ECG arrhythmia (MIT-BIH)
PPG/                    # PPG (PPG-DaLiA)
EMG/                    # EMG (NinaPro)
Apnea/                  # Sleep apnea detection (Apnea-ECG)
NetworkIntrusion/       # Network intrusion (CICIDS2017)
MachineSound/           # Machine-sound anomaly (MIMII/DCASE)
SpacecraftTelemetry/    # Spacecraft telemetry (NASA SMAP/MSL)
IndustrialVibration/    # Industrial vibration
Earthquakes/            # UCR Earthquakes

data-synthetic-kpr-simple/     # KPR stress-test synthetic generator
data-synthetic-earthquake/     # Synthetic foreshock-cluster analogue
```

Each benchmark folder contains a `main.py` that injects dataset-specific defaults and delegates all training logic to `model/main.py`. Dataset-specific data loaders (`signal_data.py`) and download helpers live alongside it.

## Installation

```bash
pip install -r requirements.txt
```

## Usage

### Running a benchmark

```bash
cd ECG
python main.py \
  --models isn,cnn,lstm,gru,transformer \
  --balance_train \
  --epochs 30 \
  --mitdb_dir ../data/mitdb/ \
  --patience 10
```

Each benchmark folder has a `README.md` with dataset-specific instructions and download links.

### Downloading datasets

Several benchmarks include a download helper:

```bash
cd MachineSound && python download_dcase2020.py
cd NetworkIntrusion && python download_network_intrusion.py
cd SpacecraftTelemetry && python download_telemetry.py
```

### Synthetic KPR stress test

```bash
cd data-synthetic-kpr-simple
python generate.py
cd ../model
python synthetic_kpr_simple_full_ablation.py
```

### Running ablations

```bash
cd model
python ablation_runner.py
```

## Model overview

The ISN model (`model/isn.py`) features:

- Max-token adaptive pooling before KPR/synapse simulation
- Temporal receptor readout in addition to lattice histogram
- Multiscale temporal tokenizer
- Input channel attention (squeeze-excitation)
- Residual CNN / global signal branch
- Learned KPR mixture gate between proofreading and direct binding

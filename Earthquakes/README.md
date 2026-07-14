# v17_Earthquakes

Benchmark runner for the UCR 2018 Earthquakes dataset using the shared
`v17/isn.py` implementation.

Dataset facts from the UCR Earthquakes description:

- train size: `322`
- test size: `139`
- length: `512`
- classes: `2`
- type: `SENSOR`

The runner keeps the official UCR train/test split and creates a validation split
from the training partition only for early stopping.

Files are expected under:

- `../data/ucr_earthquakes/raw/Earthquakes_TRAIN.txt`
- `../data/ucr_earthquakes/raw/Earthquakes_TEST.txt`

Run:

```bash
python3 main.py \
  --models isn,cnn,lstm,gru,transformer \
  --balance_train \
  --repeats 5 \
  --epochs 30 \
  --patience 8
```

KPR ablation:

```bash
python3 main.py \
  --models isn \
  --window_zscore \
  --balance_train \
  --repeats 10 \
  --epochs 30 \
  --patience 8 \
  --early_stop_metric auprc \
  --isn_kpr_enabled \
  --out_dir output_kpr_ablation/kpr

python3 main.py \
  --models isn \
  --window_zscore \
  --balance_train \
  --repeats 10 \
  --epochs 30 \
  --patience 8 \
  --early_stop_metric auprc \
  --no-isn_kpr_enabled \
  --out_dir output_kpr_ablation/no_kpr
```

On the cluster, submit `job_gpu_kpr_ablation.sh` to run both conditions with
the same seeds and hyperparameters.

Outputs are written under the selected `--out_dir` as `run_YYYYmmdd_HHMMSS/` directories. By default this is `output/run_YYYYmmdd_HHMMSS/`:

- `dataset_meta.json`
- `results_all.json`
- `results_val_all.json`
- `results_summary.json`
- `results_val_summary.json`

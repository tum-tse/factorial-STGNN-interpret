# Factorial STGNN: METR-LA example

Four comparable models combine a GCN or GAT spatial layer with a BiLSTM or Transformer temporal layer. This repository contains the training code and core CKA evaluation for **METR-LA**. Data, checkpoints and results are not included.

## Requirements

Python 3.10+ and the packages in `requirements.txt`. From this folder:

```bash
python -m venv .venv
source .venv/bin/activate  # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Place your own METR-LA files in `data/metr_la/`:

| File | Expected contents |
| --- | --- |
| `dataset.npy` | Traffic speeds, shape `[time, nodes]` or `[time, nodes, features]` (first feature used) |
| `matrix.npy` | Adjacency matrix, shape `[nodes, nodes]` |

## Run

Run these commands from this folder in Bash. Train all four cells with seed 42:

```bash
for spatial in gcn gat; do
  for temporal in bilstm transformer; do
    python train.py --model factorial --data data/metr_la --dataset metrla \
      --spatial-slot "$spatial" --temporal-slot "$temporal" --seed 42 --epochs 100
  done
done
```

Checkpoints and metrics are written under `results/factorial/metrla/`. Evaluate the four checkpoints:

```bash
python evaluate_factorial.py \
  --checkpoints results/factorial/metrla/seed*/best_model.pt \
  --data data/metr_la \
  --output-dir results/factorial/cka_analysis/metrla
```

To check the four model configurations without data, run `python -m models.factorial.test_symmetry`.

## Files

- `train.py`: training and checkpoint creation.
- `evaluate_factorial.py`: CKA, factorial contrasts and oversmoothing evaluation.
- `models/factorial/`: shared model template, interchangeable layers and architecture check.
- `data/loader.py`: NumPy data loading and graph construction.
- `interpretability/`: CKA and oversmoothing calculations.
- `utils/metrics.py`: forecasting metrics.
- `requirements.txt`: Python dependencies.

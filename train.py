"""
Unified training script.

Usage
-----
    # default: GAT-BiLSTM on METR-LA
    python train.py

    # override dataset or model via CLI
    python train.py --model gat_bilstm --data ../data/metr_la --epochs 100

Configuration lives in the Config dataclass below.
The same script works for any model that exposes:
    forward(x_hist, graph_data)
    graph_input_key() -> str

Checkpoints are saved under:
    results/<model_tag>/<dataset_tag>/<timestamp>/
        best_model.pt   — best validation MAE
        last_model.pt   — final epoch
        run_log.txt     — epoch-by-epoch metrics
        config.json     — full run configuration
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import dataclass, asdict
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

# ---------------------------------------------------------------------------
# Make framework importable regardless of where the script is called from
# ---------------------------------------------------------------------------
_ROOT = Path(__file__).resolve().parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from data.loader import load_dataset, TrafficDataset
from utils.metrics import masked_mae, masked_rmse, compute_metrics


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass
class Config:
    # --- data ---
    data_dir:     str   = "../data/metr_la"
    dataset_tag:  str   = "metrla"
    t_in:         int   = 12     # lookback  (12 × 5 min = 60 min)
    t_out:        int   = 12     # horizon   (12 × 5 min = 60 min)
    train_ratio:  float = 0.7
    val_ratio:    float = 0.1

    # --- model ---
    model_name:   str   = "gat_bilstm"
    # GAT-BiLSTM specific
    gat_hidden:   int   = 64
    num_heads:    int   = 4
    attn_drop:    float = 0.1
    feat_drop:    float = 0.1
    bilstm_hidden: int  = 64
    bilstm_layers: int  = 2
    bilstm_dropout: float = 0.1
    # GCN-BiLSTM specific  (ignored for other models)
    gcn_hidden:   int   = 64
    gcn_layers:   int   = 3
    gcn_dropout:  float = 0.1
    # SAT-BiLSTM specific  (ignored for other models)
    sat_hidden:   int   = 64
    sat_heads:    int   = 4
    sat_layers:   int   = 2
    sat_ffn_dim:  int   = 128
    sat_attn_drop: float = 0.1
    sat_feat_drop: float = 0.1
    use_adj_bias: bool  = True
    # Mamba-2 specific  (ignored for BiLSTM models)
    mamba_hidden:     int   = 64
    d_state:          int   = 64
    d_conv:           int   = 4
    expand:           int   = 2
    headdim:          int   = 32
    num_mamba_layers: int   = 2
    mamba_dropout:    float = 0.1
    # STGCN specific  (ignored when model_name != stgcn)
    blocks:       list  = None    # e.g. [[1,16,64],[64,16,64]]
    Kt:           int   = 3
    Ks:           int   = 2
    dropout:      float = 0.0
    # Factorial template specific (ignored when model_name != factorial)
    # Hyperparameters shared across all 4 cells: width/depth here, plus
    # gcn_dropout, num_heads/attn_drop (reused as GAT slot heads/dropout),
    # and bilstm_dropout (reused as the biLSTM slot's dropout) above.
    d_model:             int   = 64
    num_blocks:          int   = 2
    spatial_slot:        str   = "gcn"             # gcn | gat
    temporal_slot:       str   = "bilstm"          # bilstm | transformer
    block_order:         str   = "spatial_first"   # spatial_first | temporal_first
    transformer_heads:   int   = 4
    transformer_ffn_dim: int   = 128
    transformer_dropout: float = 0.1

    # --- training ---
    epochs:       int   = 100
    batch_size:   int   = 32
    lr:           float = 1e-3
    weight_decay: float = 1e-4
    grad_clip:    float = 5.0
    patience:     int   = 20     # early stopping

    # --- reporting ---
    horizon_steps: list = None   # default set in main()

    # --- misc ---
    seed:         int   = 42
    device:       str   = "cuda" if torch.cuda.is_available() else "cpu"
    num_workers:  int   = 0      # set to 4 on Linux

    def __post_init__(self):
        if self.blocks is None:
            self.blocks = [[1, 16, 64], [64, 16, 64]]
        if self.horizon_steps is None:
            self.horizon_steps = [3, 6, 12]   # 15 / 30 / 60 min for 5-min data


# ---------------------------------------------------------------------------
# Model factory
# ---------------------------------------------------------------------------

def build_model(cfg: Config, num_nodes: int, in_feats: int = 1) -> nn.Module:
    if cfg.model_name == "gat_bilstm":
        from models.gat_bilstm import GATBiLSTMForecaster
        return GATBiLSTMForecaster(
            in_feats       = in_feats,
            lookback       = cfg.t_in,
            gat_hidden     = cfg.gat_hidden,
            num_heads      = cfg.num_heads,
            attn_drop      = cfg.attn_drop,
            feat_drop      = cfg.feat_drop,
            bilstm_hidden  = cfg.bilstm_hidden,
            bilstm_layers  = cfg.bilstm_layers,
            bilstm_dropout = cfg.bilstm_dropout,
            horizon        = cfg.t_out,
            num_nodes      = num_nodes,
        )
    elif cfg.model_name == "gcn_bilstm":
        from models.gcn_bilstm import GCNBiLSTMForecaster
        return GCNBiLSTMForecaster(
            in_feats       = in_feats,
            lookback       = cfg.t_in,
            gcn_hidden     = cfg.gcn_hidden,
            gcn_layers     = cfg.gcn_layers,
            gcn_dropout    = cfg.gcn_dropout,
            bilstm_hidden  = cfg.bilstm_hidden,
            bilstm_layers  = cfg.bilstm_layers,
            bilstm_dropout = cfg.bilstm_dropout,
            horizon        = cfg.t_out,
            num_nodes      = num_nodes,
        )
    elif cfg.model_name == "sat_bilstm":
        from models.sat_bilstm import SATBiLSTMForecaster
        return SATBiLSTMForecaster(
            in_feats       = in_feats,
            lookback       = cfg.t_in,
            sat_hidden     = cfg.sat_hidden,
            sat_heads      = cfg.sat_heads,
            sat_layers     = cfg.sat_layers,
            sat_ffn_dim    = cfg.sat_ffn_dim,
            sat_attn_drop  = cfg.sat_attn_drop,
            sat_feat_drop  = cfg.sat_feat_drop,
            use_adj_bias   = cfg.use_adj_bias,
            bilstm_hidden  = cfg.bilstm_hidden,
            bilstm_layers  = cfg.bilstm_layers,
            bilstm_dropout = cfg.bilstm_dropout,
            horizon        = cfg.t_out,
            num_nodes      = num_nodes,
        )
    elif cfg.model_name == "gat_mamba2":
        from models.mamba_models import GATMamba2Forecaster
        return GATMamba2Forecaster(
            in_feats         = in_feats,
            lookback         = cfg.t_in,
            gat_hidden       = cfg.gat_hidden,
            num_heads        = cfg.num_heads,
            attn_drop        = cfg.attn_drop,
            feat_drop        = cfg.feat_drop,
            mamba_hidden     = cfg.mamba_hidden,
            d_state          = cfg.d_state,
            d_conv           = cfg.d_conv,
            expand           = cfg.expand,
            headdim          = cfg.headdim,
            num_mamba_layers = cfg.num_mamba_layers,
            mamba_dropout    = cfg.mamba_dropout,
            horizon          = cfg.t_out,
            num_nodes        = num_nodes,
        )
    elif cfg.model_name == "gcn_mamba2":
        from models.mamba_models import GCNMamba2Forecaster
        return GCNMamba2Forecaster(
            in_feats         = in_feats,
            lookback         = cfg.t_in,
            gcn_hidden       = cfg.gcn_hidden,
            gcn_layers       = cfg.gcn_layers,
            gcn_dropout      = cfg.gcn_dropout,
            mamba_hidden     = cfg.mamba_hidden,
            d_state          = cfg.d_state,
            d_conv           = cfg.d_conv,
            expand           = cfg.expand,
            headdim          = cfg.headdim,
            num_mamba_layers = cfg.num_mamba_layers,
            mamba_dropout    = cfg.mamba_dropout,
            horizon          = cfg.t_out,
            num_nodes        = num_nodes,
        )
    elif cfg.model_name == "sat_mamba2":
        from models.mamba_models import SATMamba2Forecaster
        return SATMamba2Forecaster(
            in_feats         = in_feats,
            lookback         = cfg.t_in,
            sat_hidden       = cfg.sat_hidden,
            sat_heads        = cfg.sat_heads,
            sat_layers       = cfg.sat_layers,
            sat_ffn_dim      = cfg.sat_ffn_dim,
            sat_attn_drop    = cfg.sat_attn_drop,
            sat_feat_drop    = cfg.sat_feat_drop,
            use_adj_bias     = cfg.use_adj_bias,
            mamba_hidden     = cfg.mamba_hidden,
            d_state          = cfg.d_state,
            d_conv           = cfg.d_conv,
            expand           = cfg.expand,
            headdim          = cfg.headdim,
            num_mamba_layers = cfg.num_mamba_layers,
            mamba_dropout    = cfg.mamba_dropout,
            horizon          = cfg.t_out,
            num_nodes        = num_nodes,
        )
    elif cfg.model_name == "stgcn":
        from models.stgcn import STGCN
        return STGCN(
            num_nodes            = num_nodes,
            num_features         = in_feats,
            num_timesteps_input  = cfg.t_in,
            num_timesteps_output = cfg.t_out,
            blocks               = cfg.blocks,
            K                    = cfg.Ks,
            Kt                   = cfg.Kt,
            dropout              = cfg.dropout,
        )
    elif cfg.model_name == "factorial":
        from models.factorial.template import FactorialSTModel
        return FactorialSTModel(
            in_feats            = in_feats,
            lookback            = cfg.t_in,
            horizon             = cfg.t_out,
            num_nodes           = num_nodes,
            d_model             = cfg.d_model,
            num_blocks          = cfg.num_blocks,
            spatial_slot        = cfg.spatial_slot,
            temporal_slot       = cfg.temporal_slot,
            block_order         = cfg.block_order,
            gcn_dropout         = cfg.gcn_dropout,
            gat_heads           = cfg.num_heads,
            gat_dropout         = cfg.attn_drop,
            lstm_dropout        = cfg.bilstm_dropout,
            transformer_heads   = cfg.transformer_heads,
            transformer_ffn_dim = cfg.transformer_ffn_dim,
            transformer_dropout = cfg.transformer_dropout,
        )
    elif cfg.model_name == "stgcn_1block":
        from models.stgcn import STGCN_1Block
        return STGCN_1Block(
            num_nodes            = num_nodes,
            num_features         = in_feats,
            num_timesteps_input  = cfg.t_in,
            num_timesteps_output = cfg.t_out,
            blocks               = cfg.blocks,
            K                    = cfg.Ks,
            Kt                   = cfg.Kt,
            dropout              = cfg.dropout,
        )
    else:
        raise ValueError(f"Unknown model_name: {cfg.model_name!r}")


# ---------------------------------------------------------------------------
# Train / eval one epoch
# ---------------------------------------------------------------------------

def _call(model, x, graph_data, device):
    """Unified forward call regardless of graph representation."""
    return model(x.to(device), graph_data.to(device))


def train_epoch(model, loader, graph_data, optimizer, device, scaler, grad_clip):
    model.train()
    total_loss, n = 0.0, 0
    for X, y in loader:
        optimizer.zero_grad()
        pred = _call(model, X, graph_data, device)           # [B, H, N]
        y    = y.to(device)

        pred_d = pred * scaler["std"] + scaler["mean"]       # denormalise
        y_d    = y    * scaler["std"] + scaler["mean"]

        loss = masked_mae(pred_d, y_d)
        loss.backward()
        if grad_clip:
            nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()

        total_loss += loss.item() * X.size(0)
        n          += X.size(0)
    return total_loss / n


@torch.no_grad()
def eval_epoch(model, loader, graph_data, device, scaler):
    model.eval()
    all_pred, all_y = [], []
    for X, y in loader:
        pred = _call(model, X, graph_data, device)
        all_pred.append((pred * scaler["std"] + scaler["mean"]).cpu().numpy())
        all_y.append((y    * scaler["std"] + scaler["mean"]).numpy())
    preds  = np.concatenate(all_pred, axis=0)   # [N_samples, H, nodes]
    labels = np.concatenate(all_y,    axis=0)
    return preds, labels


# ---------------------------------------------------------------------------
# Checkpoint helpers
# ---------------------------------------------------------------------------

def _save_checkpoint(path, model, optimizer, epoch, cfg, scaler, graph_key, graph_data):
    torch.save({
        "model_state_dict":     model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "epoch":                epoch,
        "config":               asdict(cfg),
        "scaler":               scaler,
        "graph_key":            graph_key,
        "graph_data":           graph_data.cpu(),
    }, path)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(cfg: Config | None = None):
    if cfg is None:
        parser = argparse.ArgumentParser()
        parser.add_argument("--model",   default="gat_bilstm")
        parser.add_argument("--data",    default="../data/metr_la")
        parser.add_argument("--dataset", default="metrla")
        parser.add_argument("--epochs",  type=int, default=100)
        parser.add_argument("--seed",    type=int, default=42)
        # Factorial template: pick one of the four cells.
        parser.add_argument("--spatial-slot",  default="gcn",
                            choices=["gcn", "gat"])
        parser.add_argument("--temporal-slot", default="bilstm",
                            choices=["bilstm", "transformer"])
        parser.add_argument("--block-order",   default="spatial_first",
                            choices=["spatial_first", "temporal_first"])
        args = parser.parse_args()
        cfg  = Config(
            model_name    = args.model,
            data_dir      = args.data,
            dataset_tag   = args.dataset,
            epochs        = args.epochs,
            seed          = args.seed,
            spatial_slot  = args.spatial_slot,
            temporal_slot = args.temporal_slot,
            block_order   = args.block_order,
        )

    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    device = torch.device(cfg.device)

    # --- output directory ---
    ts      = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = Path("results") / cfg.model_name / cfg.dataset_tag / f"seed{cfg.seed}_{ts}"
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "run_log.txt"

    def log(msg: str):
        ts_str = datetime.now().strftime("%H:%M:%S")
        line   = f"[{ts_str}] {msg}"
        print(line, flush=True)
        with open(log_path, "a") as f:
            f.write(line + "\n")

    log(f"=== {cfg.model_name.upper()} on {cfg.dataset_tag.upper()} | seed={cfg.seed} ===")
    log(f"Output: {out_dir}")

    # --- data ---
    data_dir = str(Path(__file__).parent / cfg.data_dir)
    data = load_dataset(
        data_dir    = data_dir,
        t_in        = cfg.t_in,
        t_out       = cfg.t_out,
        train_ratio = cfg.train_ratio,
        val_ratio   = cfg.val_ratio,
    )
    scaler    = {"mean": data["mean"], "std": data["std"]}
    num_nodes = data["num_nodes"]

    train_ds = TrafficDataset(data["train"], cfg.t_in, cfg.t_out)
    val_ds   = TrafficDataset(data["val"],   cfg.t_in, cfg.t_out)
    test_ds  = TrafficDataset(data["test"],  cfg.t_in, cfg.t_out)

    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size,
                              shuffle=True,  num_workers=cfg.num_workers, pin_memory=True)
    val_loader   = DataLoader(val_ds,   batch_size=cfg.batch_size,
                              shuffle=False, num_workers=cfg.num_workers, pin_memory=True)
    test_loader  = DataLoader(test_ds,  batch_size=cfg.batch_size,
                              shuffle=False, num_workers=cfg.num_workers, pin_memory=True)

    log(f"train={len(train_ds)}  val={len(val_ds)}  test={len(test_ds)} samples")

    # --- model ---
    model = build_model(cfg, num_nodes=num_nodes, in_feats=1).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    log(f"Model: {cfg.model_name}  params={n_params:,}")

    graph_key  = model.graph_input_key()
    graph_data = data[graph_key].to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr,
                                 weight_decay=cfg.weight_decay)

    # --- training loop ---
    best_val_mae = float("inf")
    patience_ctr = 0
    t0           = time.time()

    for epoch in range(1, cfg.epochs + 1):
        train_loss = train_epoch(model, train_loader, graph_data,
                                 optimizer, device, scaler, cfg.grad_clip)

        val_preds, val_labels = eval_epoch(model, val_loader, graph_data, device, scaler)
        val_metrics = compute_metrics(val_preds, val_labels,
                                      horizon_steps=cfg.horizon_steps)
        val_mae = val_metrics["mae"]

        improved = val_mae < best_val_mae
        if improved:
            best_val_mae = val_mae
            patience_ctr = 0
            _save_checkpoint(out_dir / "best_model.pt", model, optimizer, epoch,
                             cfg, scaler, graph_key, data[graph_key])
            flag = " << best"
        else:
            patience_ctr += 1
            flag = f" (no improve {patience_ctr}/{cfg.patience})"

        h_str = "  ".join(
            f"h{h}:{val_metrics[f'mae_h{h}']:.4f}"
            for h in cfg.horizon_steps
        )
        log(f"epoch {epoch:03d}  train_mae={train_loss:.4f}  "
            f"val_mae={val_metrics['mae']:.4f}  val_rmse={val_metrics['rmse']:.4f}  "
            f"[{h_str}]{flag}")

        if patience_ctr >= cfg.patience:
            log(f"Early stopping after {epoch} epochs.")
            break

    elapsed = time.time() - t0
    log(f"Training done in {elapsed/60:.1f} min")

    # --- test set evaluation ---
    log("--- Test set evaluation (best model) ---")
    ckpt = torch.load(out_dir / "best_model.pt", map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])

    test_preds, test_labels = eval_epoch(model, test_loader, graph_data, device, scaler)
    test_metrics = compute_metrics(test_preds, test_labels,
                                   horizon_steps=cfg.horizon_steps)

    for k, v in test_metrics.items():
        log(f"  test {k:12s} = {v:.4f}")

    # --- save artefacts ---
    np.save(out_dir / "test_preds.npy",  test_preds)
    np.save(out_dir / "test_labels.npy", test_labels)

    results = {
        "config":       asdict(cfg),
        "test_metrics": {k: float(v) for k, v in test_metrics.items()},
        "best_val_mae": float(best_val_mae),
        "elapsed_s":    elapsed,
        "n_params":     n_params,
    }
    with open(out_dir / "results.json", "w") as f:
        json.dump(results, f, indent=2)

    log(f"All artefacts saved to {out_dir}")
    return out_dir


if __name__ == "__main__":
    main()

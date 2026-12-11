"""
Traffic forecasting metrics.

All functions work on both numpy arrays and torch tensors.
Zeros are masked out (null_val=0.0) — standard in traffic benchmarks because
missing/closed sensors report zero, which would otherwise inflate error.
"""

from __future__ import annotations
import numpy as np
import torch


def masked_mae(preds, labels, null_val: float = 0.0):
    if torch.is_tensor(preds):
        mask = (labels != null_val).float()
        mask /= mask.mean().clamp(min=1e-8)
        loss = torch.abs(preds - labels) * mask
        return torch.nan_to_num(loss).mean()
    mask = (labels != null_val).astype(float)
    mask /= mask.mean().clip(1e-8)
    return float(np.nanmean(np.abs(preds - labels) * mask))


def masked_rmse(preds, labels, null_val: float = 0.0):
    if torch.is_tensor(preds):
        mask = (labels != null_val).float()
        mask /= mask.mean().clamp(min=1e-8)
        loss = (preds - labels) ** 2 * mask
        return torch.nan_to_num(loss).mean().sqrt()
    mask = (labels != null_val).astype(float)
    mask /= mask.mean().clip(1e-8)
    return float(np.sqrt(np.nanmean((preds - labels) ** 2 * mask)))


def masked_mape(preds, labels, null_val: float = 0.0, eps: float = 1e-8):
    if torch.is_tensor(preds):
        mask = (labels.abs() > eps).float()
        mask /= mask.mean().clamp(min=1e-8)
        loss = torch.abs((preds - labels) / (labels.abs() + eps)) * mask
        return torch.nan_to_num(loss).mean() * 100.0
    mask = (np.abs(labels) > eps).astype(float)
    mask /= mask.mean().clip(1e-8)
    return float(np.nanmean(np.abs((preds - labels) / (np.abs(labels) + eps)) * mask) * 100.0)


def compute_metrics(
    preds:          np.ndarray,
    labels:         np.ndarray,
    horizon_steps:  list[int] | None = None,
    null_val:       float = 0.0,
) -> dict:
    """
    Compute overall and per-horizon metrics.

    Parameters
    ----------
    preds, labels   : [n_samples, T_out, N]  (denormalised)
    horizon_steps   : 1-indexed step numbers to report individually,
                      e.g. [3, 6, 12] for 15/30/60 min at 5-min resolution
    null_val        : value to mask out (typically 0.0)

    Returns
    -------
    dict with keys  mae, rmse, mape  (overall)
    and             mae_h{k}, rmse_h{k}, mape_h{k}  per horizon step
    """
    results = {
        "mae":  masked_mae(preds,  labels,  null_val),
        "rmse": masked_rmse(preds, labels,  null_val),
        "mape": masked_mape(preds, labels,  null_val),
    }
    if horizon_steps:
        for h in horizon_steps:
            p = preds[:, h - 1, :]
            l = labels[:, h - 1, :]
            results[f"mae_h{h}"]  = masked_mae(p,  l,  null_val)
            results[f"rmse_h{h}"] = masked_rmse(p, l,  null_val)
            results[f"mape_h{h}"] = masked_mape(p, l,  null_val)
    return results

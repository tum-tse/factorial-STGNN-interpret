"""
Unified data loader for NPY traffic datasets (METR-LA, PEMS-Bay, Chengdu, Shenzhen).

Produces both graph representations so any model can pick what it needs:
  - edge_index  : [2, E]  torch.LongTensor   (for GAT / BiLSTM / message-passing models)
  - cheb_polys  : [Ks, N, N] torch.FloatTensor (for STGCN spectral convolution)

Expected on-disk layout:
    <data_dir>/
        dataset.npy   [T, N] or [T, N, F]  — time series (first feature used if 3-D)
        matrix.npy    [N, N]                — adjacency matrix
"""

from __future__ import annotations
import os
import numpy as np
import torch
from torch.utils.data import Dataset


# ---------------------------------------------------------------------------
# Graph utilities
# ---------------------------------------------------------------------------

def _scaled_laplacian(A: np.ndarray) -> np.ndarray:
    n = A.shape[0]
    d = A.sum(axis=1)
    L = np.diag(d) - A
    for i in range(n):
        for j in range(n):
            if d[i] > 0 and d[j] > 0:
                L[i, j] /= np.sqrt(d[i] * d[j])
    lam = np.linalg.eigvals(L).max().real
    return 2 * L / lam - np.eye(n)


def _cheb_poly(L: np.ndarray, Ks: int) -> np.ndarray:
    n = L.shape[0]
    polys = [np.eye(n), L.copy()]
    for _ in range(2, Ks):
        polys.append(2 * L @ polys[-1] - polys[-2])
    return np.stack(polys, axis=0)          # [Ks, N, N]


def _adj_to_edge_index(adj: np.ndarray) -> torch.Tensor:
    rows, cols = np.where(adj > 0)
    return torch.tensor(np.stack([rows, cols], axis=0), dtype=torch.long)


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class TrafficDataset(Dataset):
    """
    Sliding-window supervised dataset.

    Each item:
        X : [t_in,  N, 1]  float32  — normalised speed history
        y : [t_out, N]     float32  — normalised speed targets
    """

    def __init__(self, data: np.ndarray, t_in: int, t_out: int):
        self.data  = data          # [T, N]
        self.t_in  = t_in
        self.t_out = t_out
        T = data.shape[0]
        self.length = T - t_in - t_out + 1
        if self.length <= 0:
            raise ValueError(f"Not enough timesteps ({T}) for t_in={t_in} + t_out={t_out}")

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, i: int):
        X = self.data[i : i + self.t_in][:, :, np.newaxis].astype(np.float32)   # [t_in, N, 1]
        y = self.data[i + self.t_in : i + self.t_in + self.t_out].astype(np.float32)  # [t_out, N]
        return X, y


# ---------------------------------------------------------------------------
# Main loader
# ---------------------------------------------------------------------------

def load_dataset(
    data_dir:    str,
    t_in:        int   = 12,
    t_out:       int   = 12,
    train_ratio: float = 0.7,
    val_ratio:   float = 0.1,
    cheb_order:  int   = 2,
) -> dict:
    """
    Load and preprocess a traffic dataset.

    Parameters
    ----------
    data_dir    : directory containing dataset.npy and matrix.npy
    t_in        : number of input timesteps (lookback window)
    t_out       : number of output timesteps (prediction horizon)
    train_ratio : fraction of time series used for training
    val_ratio   : fraction used for validation
    cheb_order  : Chebyshev polynomial order (Ks) for STGCN

    Returns
    -------
    dict with keys:
        train, val, test   : np.ndarray [T_split, N]  (standardised)
        mean, std          : float  (training-set statistics; recompute per dataset)
        edge_index         : torch.LongTensor  [2, E]
        cheb_polys         : torch.FloatTensor [Ks, N, N]
        num_nodes          : int
        t_in, t_out        : int  (echoed back for convenience)
    """
    data = np.load(os.path.join(data_dir, "dataset.npy"))
    adj  = np.load(os.path.join(data_dir, "matrix.npy"))

    if data.ndim == 3:
        data = data[:, :, 0]          # keep first feature (speed)

    T, N = data.shape
    n_train = int(T * train_ratio)
    n_val   = int(T * val_ratio)
    n_test  = T - n_train - n_val

    train_raw = data[:n_train]
    val_raw   = data[n_train : n_train + n_val]
    test_raw  = data[n_train + n_val :]

    # Standardise using training statistics only
    mean = float(train_raw.mean())
    std  = float(train_raw.std())

    train = (train_raw - mean) / std
    val   = (val_raw   - mean) / std
    test  = (test_raw  - mean) / std

    # Graph: build both representations from the same adjacency matrix
    L_tilde    = _scaled_laplacian(adj)
    cheb_polys = torch.FloatTensor(_cheb_poly(L_tilde, cheb_order))
    edge_index  = _adj_to_edge_index(adj)

    print(f"[DATA] {os.path.basename(data_dir):12s}  T={T}  N={N}  "
          f"train={n_train}  val={n_val}  test={n_test}")
    print(f"[DATA] mean={mean:.4f}  std={std:.4f}")
    print(f"[GRAPH] edges={edge_index.shape[1]}  cheb_order={cheb_order}")

    return {
        "train":      train,
        "val":        val,
        "test":       test,
        "mean":       mean,
        "std":        std,
        "edge_index":  edge_index,
        "cheb_polys":  cheb_polys,
        "num_nodes":   N,
        "t_in":        t_in,
        "t_out":       t_out,
    }

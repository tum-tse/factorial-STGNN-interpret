"""
Centered Kernel Alignment (CKA) utilities.

Two CKA estimators are provided:

  cka()               -- biased/centred Gram CKA
  cka_unbiased()      -- minibatch unbiased HSIC linear CKA
                         (Nguyen, Raghu & Kornblith 2021; batch-size independent)

The factorial evaluation uses the unbiased estimator.

Also provided:
  procrustes_distance()   -- normalized orthogonal Procrustes distance [0,1]
                             (robustness cross-check; Ding et al. 2021)
  extract_probe_activations()  -- hook-based extraction using get_probe_registry()
  compute_cross_cka_matrix()   -- pairwise CKA between two activation dicts
                                  (for cross-cell and within-cell trajectory)
  pool_activations()           -- reshape [total_B, N, T, d] → [n_samples, features]

For reproducible comparisons, use the same max_batches setting and a fixed
random seed when subsampling activations.
"""

from __future__ import annotations
import numpy as np
import torch
from torch import nn
from typing import Literal


# ---------------------------------------------------------------------------
# Gram matrices
# ---------------------------------------------------------------------------

def gram_linear(x: np.ndarray) -> np.ndarray:
    return x @ x.T


def gram_rbf(x: np.ndarray, threshold: float = 1.0) -> np.ndarray:
    dot  = x @ x.T
    sq   = np.diag(dot)
    dist = sq[:, None] + sq[None, :] - 2 * dot
    return np.exp(-dist / (2 * threshold ** 2))


def center_gram(gram: np.ndarray) -> np.ndarray:
    n    = gram.shape[0]
    unit = np.ones((n, n)) / n
    return gram - unit @ gram - gram @ unit + unit @ gram @ unit


def cka(gram_x: np.ndarray, gram_y: np.ndarray) -> float:
    gx = center_gram(gram_x)
    gy = center_gram(gram_y)
    num  = (gx.ravel() @ gy.ravel())
    denom = np.linalg.norm(gx) * np.linalg.norm(gy)
    return float(num / denom) if denom > 0 else 0.0


# ---------------------------------------------------------------------------
# Activation extractor (registry-based, model-agnostic)
# ---------------------------------------------------------------------------

class ActivationExtractor:
    """
    Register forward hooks on any set of named modules.

    Usage
    -----
        registry = model.get_layer_registry()
        extractor = ActivationExtractor(registry)
        extractor.register()
        # run forward passes ...
        acts = extractor.collect()   # dict[name -> list of np.ndarray]
        extractor.remove()
    """

    def __init__(self, layer_registry: dict[str, nn.Module]):
        self.registry = layer_registry
        self._hooks   = []
        self._buffer: dict[str, list] = {k: [] for k in layer_registry}

    def register(self):
        for name, module in self.registry.items():
            def _hook(mod, inp, out, _name=name):
                # LSTM returns (output, (h_n, c_n)) — keep only output tensor
                if isinstance(out, tuple):
                    out = out[0]
                self._buffer[_name].append(out.detach().cpu().numpy())
            self._hooks.append(module.register_forward_hook(_hook))

    def remove(self):
        for h in self._hooks:
            h.remove()
        self._hooks = []

    def collect(self) -> dict[str, np.ndarray]:
        """Concatenate all batches along axis-0 and return."""
        result = {}
        for name, chunks in self._buffer.items():
            if chunks:
                result[name] = np.concatenate(chunks, axis=0)
        return result

    def clear(self):
        for k in self._buffer:
            self._buffer[k] = []


# ---------------------------------------------------------------------------
# Extract activations over a dataloader
# ---------------------------------------------------------------------------

def extract_activations(
    model:          nn.Module,
    loader,
    graph_data:     torch.Tensor,
    device:         torch.device,
    layer_registry: dict[str, nn.Module],
    max_batches:    int = 20,
) -> dict[str, np.ndarray]:
    """
    Run the model over up to max_batches batches and collect layer activations.

    Returns dict  name -> [n_samples, ...] ndarray  (raw shapes, not flattened).
    """
    model.eval()
    extractor = ActivationExtractor(layer_registry)
    extractor.register()
    graph_data = graph_data.to(device)

    with torch.no_grad():
        for i, (X, _) in enumerate(loader):
            if i >= max_batches:
                break
            model(X.to(device), graph_data)

    activations = extractor.collect()
    extractor.remove()
    return activations


# ---------------------------------------------------------------------------
# CKA matrix computation
# ---------------------------------------------------------------------------

def compute_cka_matrix(
    activations: dict[str, np.ndarray],
    kernel:      str = "linear",
    n_subsample: int = 1000,
) -> tuple[np.ndarray, list[str]]:
    """
    Compute pairwise CKA between all layers.

    Activations are flattened to (n_samples, n_features) where n_samples
    is the first dimension (batch×nodes for GAT models, batch for STGCN).

    Returns (cka_matrix [L, L], layer_names list).
    """
    # Keep subsampling reproducible.
    np.random.seed(42)

    names = list(activations.keys())
    L     = len(names)
    flat  = {}
    for name, act in activations.items():
        flat[name] = act.reshape(act.shape[0], -1)

    n_actual = flat[names[0]].shape[0]
    print(f"  [CKA] {n_actual} samples per layer")

    mat = np.zeros((L, L))
    for i, ni in enumerate(names):
        for j, nj in enumerate(names):
            if i == j:
                mat[i, j] = 1.0
            elif i > j:
                mat[i, j] = mat[j, i]
            else:
                X = flat[ni]
                Y = flat[nj]
                if X.shape[0] > n_subsample:
                    idx = np.random.choice(X.shape[0], n_subsample, replace=False)
                    X, Y = X[idx], Y[idx]
                gfn = gram_linear if kernel == "linear" else gram_rbf
                mat[i, j] = cka(gfn(X), gfn(Y))

    return mat, names


# ===========================================================================
# Unbiased minibatch HSIC CKA  (Nguyen, Raghu & Kornblith 2021)
# ===========================================================================

def hsic_unbiased(K: np.ndarray, L: np.ndarray) -> float:
    """
    Unbiased estimator for HSIC (Song et al. 2012, used by Nguyen et al. 2021).

    K, L : n×n kernel matrices (symmetric, e.g. XX^T and YY^T).
    Returns HSIC_U, which is unbiased and batch-size independent (unlike the
    biased estimator used in cka() above).

    Formula (with K̃ = K with diagonal zeroed):
        HSIC_U = 1/(n(n-3)) * [tr(K̃L̃) + (sum K̃)(sum L̃)/((n-1)(n-2))
                                - 2 * 1^T K̃L̃ 1 / (n-2)]
    """
    n = K.shape[0]
    assert n > 3, f"hsic_unbiased needs n > 3, got n={n}"
    K = K.copy(); np.fill_diagonal(K, 0.0)
    L = L.copy(); np.fill_diagonal(L, 0.0)

    # tr(K̃L̃) = sum_ij K̃_ij L̃_ij  (both symmetric → tr(AB) = (A*B).sum())
    trace_KL  = float(np.sum(K * L))
    sum_K     = float(K.sum())
    sum_L     = float(L.sum())
    # 1^T K̃L̃ 1 = sum of all elements of K̃L̃
    one_KL_one = float((K @ L).sum())

    return (trace_KL
            + sum_K * sum_L / ((n - 1) * (n - 2))
            - 2.0 * one_KL_one / (n - 2)) / (n * (n - 3))


def cka_unbiased(X: np.ndarray, Y: np.ndarray) -> float:
    """
    Linear CKA using the unbiased minibatch HSIC estimator.

    X, Y : [n_samples, n_features].  Features are mean-centered per-column.

    CKA = HSIC_U(K, L) / sqrt(HSIC_U(K, K) * HSIC_U(L, L))
    where K = XX^T, L = YY^T.
    """
    X = X - X.mean(axis=0)
    Y = Y - Y.mean(axis=0)
    K = X @ X.T
    L = Y @ Y.T
    hsic_xy = hsic_unbiased(K, L)
    hsic_xx = hsic_unbiased(K, K)
    hsic_yy = hsic_unbiased(L, L)
    denom = np.sqrt(max(hsic_xx, 0.0) * max(hsic_yy, 0.0))
    return float(hsic_xy / denom) if denom > 1e-10 else 0.0


# ===========================================================================
# Orthogonal Procrustes distance  (Ding et al. 2021; Davari et al. 2023)
# ===========================================================================

def procrustes_distance(X: np.ndarray, Y: np.ndarray) -> float:
    """
    Normalized orthogonal Procrustes distance in [0, 1].

    d(X, Y) = 1 - ||Y^T X||_* / (||X||_F * ||Y||_F)

    Branch strategy (K@L is NOT symmetric — eigvalsh must not be used):
      n >= d : direct SVD of Y.T @ X  [d, d]  — always correct, fast when d small.
      n <  d : general eigenvalues of K@L [n, n], take real parts (eigenvalues of
               KL are real non-negative since they equal eigenvalues of the PSD
               matrix X^T Y Y^T X, but KL is not symmetric so eigvalsh is wrong).

    X, Y : [n_samples, n_features], mean-centered here.
    """
    X = X - X.mean(axis=0)
    Y = Y - Y.mean(axis=0)
    n, d = X.shape

    if n >= d:
        # Direct, correct SVD of the d×d matrix Y.T @ X
        s = np.linalg.svd(Y.T @ X, compute_uv=False)
        nuc_norm = float(s.sum())
    else:
        # n < d: eigenvalues of K@L (n×n) — eigenvalues are real non-negative
        # but K@L is not symmetric, so use general eigvals, not eigvalsh.
        K = X @ X.T
        L = Y @ Y.T
        eigvals = np.linalg.eigvals(K @ L)
        nuc_norm = float(np.sum(np.sqrt(np.maximum(eigvals.real, 0.0))))

    fro_X = float(np.linalg.norm(X, "fro"))
    fro_Y = float(np.linalg.norm(Y, "fro"))
    denom = fro_X * fro_Y
    score = nuc_norm / denom if denom > 1e-10 else 0.0
    return float(1.0 - min(score, 1.0))


# ===========================================================================
# Probe activation extraction for the factorial template
# ===========================================================================

PoolingMode = Literal["mean_nodes", "flatten_nodes"]


def pool_activations(act: np.ndarray, pooling: PoolingMode = "mean_nodes") -> np.ndarray:
    """
    Reshape a probe activation tensor to [n_samples, n_features].

    act : [total_B, N, T, d]   (concatenated over batches by ActivationExtractor)

    pooling:
      "mean_nodes"    — sample = (batch_item, timestep); features = d (avg over N)
                        → [total_B * T, d].   Fast; the default.
      "flatten_nodes" — sample = (batch_item, timestep); features = N * d
                        → [total_B * T, N*d]. High-fidelity but slow for large N.
    """
    total_B, N, T, d = act.shape
    if pooling == "mean_nodes":
        # mean over N → [total_B, T, d] → [total_B*T, d]
        return act.mean(axis=1).reshape(total_B * T, d)
    elif pooling == "flatten_nodes":
        # permute to [total_B, T, N, d] → [total_B*T, N*d]
        return act.transpose(0, 2, 1, 3).reshape(total_B * T, N * d)
    else:
        raise ValueError(f"Unknown pooling: {pooling!r}")


def extract_probe_activations(
    model:       nn.Module,
    loader,
    graph_data:  torch.Tensor,
    device:      torch.device,
    max_batches: int = 20,
    pooling:     PoolingMode = "mean_nodes",
) -> dict[str, np.ndarray]:
    """
    Extract activations at the factorial template's probe points
    (block{i}.P0..P5, final.P6) using get_probe_registry().

    Returns dict  probe_name -> [n_samples, n_features]  already pooled.
    """
    registry = model.get_probe_registry()
    raw      = extract_activations(model, loader, graph_data, device,
                                   registry, max_batches=max_batches)
    return {name: pool_activations(act, pooling) for name, act in raw.items()}


# ===========================================================================
# Cross-cell / within-cell CKA matrix (unbiased)
# ===========================================================================

def compute_cross_cka_matrix(
    acts_a:       dict[str, np.ndarray],
    acts_b:       dict[str, np.ndarray],
    n_subsample:  int = 4000,
    use_procrustes: bool = False,
) -> tuple[np.ndarray, list[str], list[str]]:
    """
    Compute pairwise CKA (or Procrustes distance) between all probes in
    acts_a and all probes in acts_b.

    Returns:
        mat         [|acts_a|, |acts_b|] — CKA values (or distances)
        names_a     probe names for rows
        names_b     probe names for cols
    """
    np.random.seed(42)   # Keep subsampling reproducible.
    names_a = list(acts_a.keys())
    names_b = list(acts_b.keys())
    mat = np.zeros((len(names_a), len(names_b)))
    fn  = procrustes_distance if use_procrustes else cka_unbiased

    for i, na in enumerate(names_a):
        for j, nb in enumerate(names_b):
            X = acts_a[na]
            Y = acts_b[nb]
            # CKA requires X[k] and Y[k] to be activations from the *same* input.
            # Use a single index set so sample correspondence is preserved.
            # min() aligns sizes when models drop the last batch differently.
            n_common = min(X.shape[0], Y.shape[0])
            n = min(n_common, n_subsample)
            idx = np.random.choice(n_common, n, replace=False)
            mat[i, j] = fn(X[idx], Y[idx])

    return mat, names_a, names_b


def compute_within_cka_matrix(
    acts:        dict[str, np.ndarray],
    n_subsample: int = 4000,
) -> tuple[np.ndarray, list[str]]:
    """Pairwise CKA across all probes of a single model (layer trajectory).
    Diagonal is fixed to 1.0 — self-comparison is always 1 by definition."""
    mat, names_a, _ = compute_cross_cka_matrix(acts, acts, n_subsample)
    np.fill_diagonal(mat, 1.0)
    return mat, names_a


# ===========================================================================
# Feature-space CKA  (valid for independent sample sets)
# ===========================================================================

def cka_feature_space(X: np.ndarray, Y: np.ndarray) -> float:
    """
    CKA on d×d feature covariance matrices — valid for INDEPENDENT sample sets.

    Standard cka_unbiased() requires PAIRED observations (same inputs through
    both models), because HSIC measures statistical dependence.  When X and Y
    are drawn independently from different datasets, E[HSIC_U] ≈ 0 regardless
    of how similar the representations are, producing spuriously near-zero CKA.

    This variant compares G_X = X^T X and G_Y = Y^T Y (the feature covariance
    structures) using the biased CKA on d×d matrices.  It answers:
    "Do both models organise their d features in the same way?"
    — which is the correct question for cross-dataset comparison.

    X : [n_A, d]  (any n_A)
    Y : [n_B, d]  (any n_B, d must match)
    Returns CKA in [0, 1].
    """
    X = X - X.mean(axis=0)
    Y = Y - Y.mean(axis=0)
    G_X = X.T @ X   # [d, d]  feature covariance (up to 1/n)
    G_Y = Y.T @ Y   # [d, d]
    return cka(G_X, G_Y)  # uses biased CKA with double-centering


# ===========================================================================
# Cross-dataset CKA  (independent subsampling — no shared input space)
# ===========================================================================

def compute_cross_dataset_cka_matrix(
    acts_by_ds:  dict[str, dict[str, np.ndarray]],
    probe_names: list[str],
    n_subsample: int = 4000,
    seed:        int = 42,
    dataset_order: list[str] | None = None,
) -> tuple[np.ndarray, list[str]]:
    """
    Build a [D, D, P] CKA tensor for D datasets and P probes.

    acts_by_ds[ds][probe] = [n_samples, n_features]

    Unlike compute_cross_cka_matrix, samples are drawn INDEPENDENTLY from
    each dataset because cross-dataset comparisons have no shared input space.
    CKA(K_A, L_B) with K_A = X_A X_A^T, L_B = X_B X_B^T measures whether
    the two representation spaces have similar intra-set geometry.

    Diagonal (i==j) is set to 1.0.  Matrix is symmetric.

    Returns (mat, datasets) where `datasets` is the row/column order actually
    used to build `mat` — callers must save/index by THIS list, not by
    re-deriving their own ordering, or row/column labels will desync from the
    data (this happened once: dataset_order defaulted to dict-key order,
    which is insertion order and can silently differ from a caller's own
    alphabetically- or config-sorted label list).
    """
    rng      = np.random.default_rng(seed)
    datasets = list(dataset_order) if dataset_order is not None else list(acts_by_ds.keys())
    D        = len(datasets)
    P        = len(probe_names)
    mat      = np.zeros((D, D, P))

    for i, ds_i in enumerate(datasets):
        for j, ds_j in enumerate(datasets):
            if i == j:
                mat[i, j, :] = 1.0
                continue
            if i > j:
                mat[i, j, :] = mat[j, i, :]
                continue
            for k, probe in enumerate(probe_names):
                X = acts_by_ds[ds_i][probe]
                Y = acts_by_ds[ds_j][probe]
                # Use independent subsampling — samples need not be paired.
                # cka_feature_space (not cka_unbiased) is correct here because
                # HSIC expects paired observations; with independent sample sets
                # E[HSIC_U] ≈ 0 regardless of representational similarity.
                idx_a = rng.choice(X.shape[0], min(n_subsample, X.shape[0]), replace=False)
                idx_b = rng.choice(Y.shape[0], min(n_subsample, Y.shape[0]), replace=False)
                mat[i, j, k] = cka_feature_space(X[idx_a], Y[idx_b])

    return mat, datasets   # [D, D, P], row/col order

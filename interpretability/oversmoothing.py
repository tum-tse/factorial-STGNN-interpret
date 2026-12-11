"""
Oversmoothing diagnostics for the factorial STGNN template.

Two complementary metrics measured at each block's spatial-residual probe (P2):
  - Dirichlet energy  E = tr(X^T L X) / (N*d)  (lower = smoother)
  - Mean Average Distance (MAD)                  (lower = smoother)

Both are averaged over the batch and timestep dimensions, then reported as a
single scalar per probe position so they can be plotted as a curve over depth.
"""

from __future__ import annotations
import numpy as np
import torch
from torch import nn


# ---------------------------------------------------------------------------
# Graph Laplacian from edge_index
# ---------------------------------------------------------------------------

def _laplacian_from_edge_index(edge_index: torch.Tensor, num_nodes: int) -> np.ndarray:
    """Unnormalized graph Laplacian L = D - A  as a numpy [N, N] array."""
    src, dst = edge_index[0].cpu().numpy(), edge_index[1].cpu().numpy()
    A = np.zeros((num_nodes, num_nodes), dtype=np.float32)
    A[src, dst] = 1.0
    A[dst, src] = 1.0          # ensure symmetry
    np.fill_diagonal(A, 0.0)   # no self-loops in L
    D = np.diag(A.sum(axis=1))
    return D - A


# ---------------------------------------------------------------------------
# Per-snapshot metrics
# ---------------------------------------------------------------------------

def _dirichlet_energy(X: np.ndarray, L: np.ndarray) -> float:
    """
    E = tr(X^T L X) / (N * d)  normalised per node-feature pair.
    X : [N, d]   (single spatial snapshot)
    L : [N, N]   (graph Laplacian)
    """
    N, d = X.shape
    return float(np.trace(X.T @ L @ X)) / (N * d)


def _mad(X: np.ndarray, L: np.ndarray) -> float:
    """
    Mean Average Distance: average pairwise distance between adjacent nodes,
    normalised by average distance to global centroid.
    MAD = mean_i[mean_{j: A_ij>0} ||h_i - h_j||] / mean_i||h_i - mean_h||
    """
    N, d = X.shape
    A = -L.copy()
    np.fill_diagonal(A, 0.0)   # adjacency from L = D - A

    centroid = X.mean(axis=0)
    dist_to_centroid = np.linalg.norm(X - centroid, axis=1)       # [N]
    mean_dist_centroid = float(dist_to_centroid.mean()) + 1e-8

    total_adj_dist = 0.0
    total_adj_pairs = 0
    for i in range(N):
        neighbours = np.where(A[i] > 0)[0]
        if len(neighbours) == 0:
            continue
        diffs = np.linalg.norm(X[neighbours] - X[i], axis=1)
        total_adj_dist   += diffs.mean()
        total_adj_pairs  += 1

    mean_adj_dist = (total_adj_dist / total_adj_pairs) if total_adj_pairs > 0 else 0.0
    return mean_adj_dist / mean_dist_centroid


# ---------------------------------------------------------------------------
# Batch-level computation over a dataloader
# ---------------------------------------------------------------------------

def compute_oversmoothing_curves(
    model:       nn.Module,
    loader,
    graph_data:  torch.Tensor,   # edge_index [2, E]
    device:      torch.device,
    max_batches: int = 10,
) -> dict[str, dict[str, float]]:
    """
    Compute Dirichlet energy and MAD at each spatial-residual probe (P2)
    across blocks, averaged over (batch, timestep) samples.

    Returns:
        {probe_name: {"dirichlet": float, "mad": float}}
    Only probes ending in ".P2" (post-spatial-residual, one per block) are
    measured, since these represent the spatial slot's output before the
    temporal step and are the natural oversmoothing measurement point.
    """
    probe_registry = model.get_probe_registry()
    spatial_probes  = {k: v for k, v in probe_registry.items()
                       if k.endswith(".P2")}
    if not spatial_probes:
        return {}

    num_nodes = model.num_nodes
    L = _laplacian_from_edge_index(graph_data, num_nodes)

    # Accumulate per-probe (energy_sum, mad_sum, count)
    accum: dict[str, list] = {k: [] for k in spatial_probes}
    handles = []

    def _make_hook(name):
        def hook(mod, inp, out):
            # out: [B, N, T, d]
            arr = out.detach().cpu().numpy()
            B, N, T, d = arr.shape
            for b in range(B):
                for t in range(T):
                    snapshot = arr[b, :, t, :]   # [N, d]
                    e = _dirichlet_energy(snapshot, L)
                    m = _mad(snapshot, L)
                    accum[name].append((e, m))
        return hook

    model.eval()
    for name, mod in spatial_probes.items():
        handles.append(mod.register_forward_hook(_make_hook(name)))

    graph_data = graph_data.to(device)
    with torch.no_grad():
        for bi, (X, _) in enumerate(loader):
            if bi >= max_batches:
                break
            model(X.to(device), graph_data)

    for h in handles:
        h.remove()

    results = {}
    for name, measurements in accum.items():
        if measurements:
            e_mean = float(np.mean([m[0] for m in measurements]))
            m_mean = float(np.mean([m[1] for m in measurements]))
            results[name] = {"dirichlet": e_mean, "mad": m_mean}
    return results

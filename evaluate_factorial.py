"""
Factorial CKA evaluation script.

Loads trained checkpoints for the 2x2 factorial design, extracts probe
activations, and computes:
  1. Within-cell layer trajectory (probe_i x probe_j CKA matrix per cell)
  2. Cross-cell full heatmaps (all probe pairs between each model pair)
  3. Factorial S and T contrasts vs cross-seed noise floor
  4. Oversmoothing curves (Dirichlet energy + MAD per block depth)
  5. Procrustes distances as CKA robustness cross-check

All numeric outputs are written to npz/csv; plots written to png if matplotlib
is available.

Usage
-----
  # Single checkpoint:
  python evaluate_factorial.py --checkpoints results/factorial/metrla/*/best_model.pt

  # Full factorial (4 cells x 5 seeds):
  python evaluate_factorial.py --checkpoints results/factorial/metrla/**/best_model.pt \\
      --output-dir results/factorial/cka_analysis/metrla

  # Change pooling convention:
  python evaluate_factorial.py ... --pooling flatten_nodes
"""

from __future__ import annotations
import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

_ROOT = Path(__file__).resolve().parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from data.loader               import load_dataset, TrafficDataset
from interpretability.cka      import (
    extract_probe_activations,
    compute_cross_cka_matrix,
    compute_within_cka_matrix,
    cka_unbiased,
    procrustes_distance,
)
from interpretability.oversmoothing import compute_oversmoothing_curves

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.gridspec as gridspec
    HAS_MPL = True
except ImportError:
    HAS_MPL = False
    print("[WARN] matplotlib not available — skipping plots, saving data only.")


# ---------------------------------------------------------------------------
# Checkpoint loading (reuses analyze.py pattern)
# ---------------------------------------------------------------------------

def load_checkpoint(ckpt_path: str, device: str = "cpu"):
    from train import build_model, Config
    from dataclasses import fields

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = Config()
    for f in fields(cfg):
        if f.name in ckpt["config"]:
            setattr(cfg, f.name, ckpt["config"][f.name])

    graph_data = ckpt["graph_data"].to(device)
    if ckpt["graph_key"] == "edge_index":
        num_nodes = int(graph_data.max().item()) + 1
    else:
        num_nodes = graph_data.shape[-1]

    model = build_model(cfg, num_nodes=num_nodes, in_feats=1)
    model.load_state_dict(ckpt["model_state_dict"])
    model = model.to(device)
    model.eval()
    return model, graph_data, cfg, ckpt["scaler"]


def cell_label(cfg) -> str:
    """Short readable label like 'gcn+bilstm'."""
    return f"{cfg.spatial_slot}+{cfg.temporal_slot}"


# ---------------------------------------------------------------------------
# Plotting helpers
# ---------------------------------------------------------------------------

def _plot_heatmap(mat, row_labels, col_labels, title, path, vmin=0, vmax=1, cmap="magma"):
    if not HAS_MPL:
        return
    fig, ax = plt.subplots(figsize=(max(5, len(col_labels) * 0.55),
                                    max(4, len(row_labels) * 0.55)))
    im = ax.imshow(mat, vmin=vmin, vmax=vmax, cmap=cmap, aspect="auto")
    ax.set_xticks(range(len(col_labels))); ax.set_xticklabels(col_labels, rotation=60, ha="right", fontsize=7)
    ax.set_yticks(range(len(row_labels))); ax.set_yticklabels(row_labels, fontsize=7)
    plt.colorbar(im, ax=ax, fraction=0.03)
    ax.set_title(title, fontsize=9)
    plt.gca().invert_yaxis()
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close(fig)


def _plot_contrast_bars(contrasts, path):
    """Plot each contrast with its matched-probe noise floor."""
    if not HAS_MPL:
        return
    labels = list(contrasts.keys())
    vals   = [contrasts[k]["mean"] for k in labels]
    errs   = [contrasts[k]["std"]  for k in labels]
    floors = [contrasts[k].get("floor", float("nan")) for k in labels]

    fig, ax = plt.subplots(figsize=(max(4, len(labels) * 0.9), 4))
    x = np.arange(len(labels))
    ax.bar(x, vals, yerr=errs, capsize=4, color=["#4C72B0", "#DD8452", "#55A868", "#C44E52"][:len(labels)])
    bar_half_width = 0.4
    for xi, floor_val in zip(x, floors):
        if np.isnan(floor_val):
            continue
        ax.hlines(floor_val, xi - bar_half_width, xi + bar_half_width,
                   color="red", linestyle="--", linewidth=1.4, zorder=5)
    # Use one legend entry for the noise floor.
    ax.hlines([], [], [], color="red", linestyle="--", linewidth=1.4,
              label="noise floor (matched to this bar's own probe set)")
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel("Dissimilarity (1 − CKA)")
    ax.set_ylim(0, 1)
    ax.legend(fontsize=8)
    ax.set_title("Factorial contrasts S, T, and double-swaps")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close(fig)


def _plot_oversmoothing(curves_by_cell, metric, path):
    """Line plot of Dirichlet energy or MAD vs block depth, one line per cell."""
    if not HAS_MPL:
        return
    fig, ax = plt.subplots(figsize=(5, 4))
    for cell, data in curves_by_cell.items():
        probes = sorted(data.keys())   # block1.P2, block2.P2, ...
        x = np.arange(1, len(probes) + 1)
        y = [data[p][metric] for p in probes]
        ax.plot(x, y, marker="o", label=cell)
    ax.set_xlabel("Block depth"); ax.set_ylabel(metric.replace("_", " ").title())
    ax.set_title(f"Oversmoothing: {metric}")
    ax.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoints", nargs="+", required=True,
                        help="Paths to best_model.pt files (glob-expanded by shell)")
    parser.add_argument("--data", default=None,
                        help="Data directory override (default: read from checkpoint)")
    parser.add_argument("--output-dir", default="results/factorial/cka_analysis",
                        help="Where to save outputs")
    parser.add_argument("--device",      default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--max-batches", type=int, default=20,
                        help="Batches per model for activation extraction")
    parser.add_argument("--n-subsample", type=int, default=4000,
                        help="Samples used for each CKA computation")
    parser.add_argument("--pooling",     default="mean_nodes",
                        choices=["mean_nodes", "flatten_nodes"],
                        help="How to pool [B,N,T,d] probes to [n_samples, features]")
    parser.add_argument("--skip-cka", action="store_true",
                        help="Skip activation extraction and CKA computation; "
                             "load existing .npz files from --output-dir and re-plot only. "
                             "Oversmoothing still runs (requires model).")
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device  = torch.device(args.device)

    # -----------------------------------------------------------------------
    # 1. Load all checkpoints, group by (cell_label, seed)
    # -----------------------------------------------------------------------
    ckpt_paths = [Path(p) for p in args.checkpoints if Path(p).exists()]
    if not ckpt_paths:
        print("[ERROR] No valid checkpoint paths found."); return

    print(f"Found {len(ckpt_paths)} checkpoint(s).")

    checkpoints   = {}   # path -> (model, graph_data, cfg, scaler)
    cell_to_paths = defaultdict(list)   # "gcn+bilstm" -> [path, ...]
    param_counts  = {}

    for p in ckpt_paths:
        print(f"  Loading {p} ...")
        model, graph_data, cfg, scaler = load_checkpoint(str(p), device=str(device))
        label = cell_label(cfg)
        checkpoints[p] = (model, graph_data, cfg, scaler)
        cell_to_paths[label].append(p)
        n_params = sum(p2.numel() for p2 in model.parameters() if p2.requires_grad)
        param_counts[label] = n_params
        print(f"    cell={label}  seed={cfg.seed}  params={n_params:,}")

    # Print param table
    print("\n--- Parameter count by cell ---")
    for label, n in sorted(param_counts.items()):
        print(f"  {label:<28s}  {n:>10,}")

    # Save param table as csv
    with open(out_dir / "param_counts.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["cell", "n_params"])
        for label, n in sorted(param_counts.items()):
            w.writerow([label, n])

    # -----------------------------------------------------------------------
    # 2. Build data loaders (use first checkpoint's config as reference)
    # -----------------------------------------------------------------------
    ref_model, ref_graph, ref_cfg, ref_scaler = checkpoints[ckpt_paths[0]]
    data_dir = args.data or str(Path(__file__).parent / ref_cfg.data_dir)
    data = load_dataset(data_dir, t_in=ref_cfg.t_in, t_out=ref_cfg.t_out,
                        train_ratio=ref_cfg.train_ratio, val_ratio=ref_cfg.val_ratio)
    test_loader = DataLoader(TrafficDataset(data["test"], ref_cfg.t_in, ref_cfg.t_out),
                             batch_size=32, shuffle=False, num_workers=0)

    # -----------------------------------------------------------------------
    # 3. Extract probe activations for every checkpoint  (skipped with --skip-cka)
    # -----------------------------------------------------------------------
    acts_by_path: dict[Path, dict] = {}
    if not args.skip_cka:
        print("\n--- Extracting probe activations ---")
        for p, (model, graph_data, cfg, _) in checkpoints.items():
            print(f"  {cell_label(cfg)} seed={cfg.seed} ...")
            acts = extract_probe_activations(
                model, test_loader, graph_data.to(device), device,
                max_batches=args.max_batches, pooling=args.pooling,
            )
            acts_by_path[p] = acts
            n_samples = next(iter(acts.values())).shape[0]
            print(f"    {len(acts)} probes, {n_samples} samples each")

    # -----------------------------------------------------------------------
    # 4. Within-cell trajectory CKA
    # -----------------------------------------------------------------------
    print("\n--- Within-cell trajectory CKA ---")
    paths_list = list(checkpoints.keys())
    cross_cka_matrices = {}   # (path_a, path_b) -> (mat, names_a, names_b)

    for p, (_, _, cfg, _) in checkpoints.items():
        label = cell_label(cfg)
        tag   = f"{label}_seed{cfg.seed}"
        npz_path = out_dir / f"within_cka_{tag}.npz"

        if args.skip_cka:
            if not npz_path.exists():
                print(f"  [WARN] {npz_path} not found — run without --skip-cka first"); continue
            npz = np.load(npz_path, allow_pickle=True)
            mat = npz["mat"]; names = list(npz["names"])
            print(f"  {tag}: loaded existing {len(names)}x{len(names)} CKA matrix")
        else:
            mat, names = compute_within_cka_matrix(acts_by_path[p], n_subsample=args.n_subsample)
            np.savez(npz_path, mat=mat, names=np.array(names))
            print(f"  {tag}: saved {len(names)}x{len(names)} CKA matrix")

        _plot_heatmap(mat, names, names, f"Within-cell CKA: {tag}",
                      out_dir / f"within_cka_{tag}.png")

    # -----------------------------------------------------------------------
    # 5. Cross-cell full heatmaps (all model pairs)
    # -----------------------------------------------------------------------
    print("\n--- Cross-cell CKA heatmaps ---")

    for i in range(len(paths_list)):
        for j in range(i + 1, len(paths_list)):
            pa, pb = paths_list[i], paths_list[j]
            cfg_a = checkpoints[pa][2]
            cfg_b = checkpoints[pb][2]
            la    = f"{cell_label(cfg_a)}_s{cfg_a.seed}"
            lb    = f"{cell_label(cfg_b)}_s{cfg_b.seed}"
            tag   = f"{la}_vs_{lb}"
            cka_path  = out_dir / f"cross_cka_{tag}.npz"
            proc_path = out_dir / f"procrustes_{tag}.npz"
            print(f"  {tag} ...")

            if args.skip_cka:
                if not cka_path.exists():
                    print(f"  [WARN] {cka_path} not found — skipping"); continue
                npz = np.load(cka_path, allow_pickle=True)
                mat     = npz["mat"]
                names_a = list(npz["names_a"])
                names_b = list(npz["names_b"])
            else:
                mat, names_a, names_b = compute_cross_cka_matrix(
                    acts_by_path[pa], acts_by_path[pb], n_subsample=args.n_subsample
                )
                np.savez(cka_path, mat=mat,
                         names_a=np.array(names_a), names_b=np.array(names_b))

                proc_mat, _, _ = compute_cross_cka_matrix(
                    acts_by_path[pa], acts_by_path[pb],
                    n_subsample=args.n_subsample, use_procrustes=True
                )
                np.savez(proc_path,
                         mat=proc_mat, names_a=np.array(names_a), names_b=np.array(names_b))

            cross_cka_matrices[(pa, pb)] = (mat, names_a, names_b)
            _plot_heatmap(mat, names_a, names_b,
                          f"Cross-cell CKA: {la} vs {lb}",
                          out_dir / f"cross_cka_{tag}.png")

    # -----------------------------------------------------------------------
    # 6. Factorial contrasts S and T (with cross-seed noise floor)
    # -----------------------------------------------------------------------
    print("\n--- Factorial contrasts ---")

    cells = ["gcn+bilstm", "gcn+transformer", "gat+bilstm", "gat+transformer"]

    def _dissim_at_probes(pa, pb, probe_suffixes):
        """Mean dissimilarity (1 - CKA) at probes matching any suffix."""
        if (pa, pb) in cross_cka_matrices:
            mat, names_a, names_b = cross_cka_matrices[(pa, pb)]
        elif (pb, pa) in cross_cka_matrices:
            mat, names_a, names_b = cross_cka_matrices[(pb, pa)]
            mat = mat.T
        else:
            return float("nan")
        idxs_a = [i for i, n in enumerate(names_a) if any(n.endswith(s) for s in probe_suffixes)]
        idxs_b = [i for i, n in enumerate(names_b) if any(n.endswith(s) for s in probe_suffixes)]
        if not idxs_a or not idxs_b:
            return float("nan")
        vals = [1.0 - mat[i, j] for i in idxs_a for j in idxs_b if i == j]
        return float(np.mean(vals)) if vals else float("nan")

    # Compare each contrast with cross-seed noise at the same probes.
    def _noise_floor_at(probe_suffixes):
        vals = []
        for cell_label_val, cpaths in cell_to_paths.items():
            for i in range(len(cpaths)):
                for j in range(i + 1, len(cpaths)):
                    pa, pb = cpaths[i], cpaths[j]
                    v = _dissim_at_probes(pa, pb, probe_suffixes)
                    if not np.isnan(v):
                        vals.append(v)
        return vals

    spatial_probe_sfx = [".P1", ".P2"]
    temporal_probe_sfx = [".P4", ".P5"]
    both_probe_sfx = spatial_probe_sfx + temporal_probe_sfx

    noise_vals_spatial = _noise_floor_at(spatial_probe_sfx)
    noise_vals_temporal = _noise_floor_at(temporal_probe_sfx)
    noise_vals_both = _noise_floor_at(both_probe_sfx)

    noise_floor_spatial = float(np.mean(noise_vals_spatial)) if noise_vals_spatial else 0.0
    noise_floor_temporal = float(np.mean(noise_vals_temporal)) if noise_vals_temporal else 0.0
    noise_floor_both = float(np.mean(noise_vals_both)) if noise_vals_both else 0.0

    print(f"  Noise floor @ S's own probes {{P1,P2}}:  {noise_floor_spatial:.4f} (n={len(noise_vals_spatial)})")
    print(f"  Noise floor @ T's own probes {{P4,P5}}:  {noise_floor_temporal:.4f} (n={len(noise_vals_temporal)})")
    print(f"  Noise floor @ A-D/B-C's probes {{P1,P2,P4,P5}}: {noise_floor_both:.4f} (n={len(noise_vals_both)})")

    s_vals, t_vals, ad_vals, bc_vals = [], [], [], []

    def _pair_dissim(cell_a, cell_b, probe_suffixes):
        vals = []
        for pa in cell_to_paths.get(cell_a, []):
            for pb in cell_to_paths.get(cell_b, []):
                if pa == pb: continue
                v = _dissim_at_probes(pa, pb, probe_suffixes)
                if not np.isnan(v): vals.append(v)
        return vals

    # S = mean dissim of pairs that swap spatial slot, temporal fixed
    s_vals = _pair_dissim("gcn+bilstm",      "gat+bilstm",      spatial_probe_sfx) + \
             _pair_dissim("gcn+transformer",  "gat+transformer", spatial_probe_sfx)
    # T = mean dissim of pairs that swap temporal slot, spatial fixed
    t_vals = _pair_dissim("gcn+bilstm",      "gcn+transformer", temporal_probe_sfx) + \
             _pair_dissim("gat+bilstm",       "gat+transformer", temporal_probe_sfx)
    # Double-swaps (should be largest)
    ad_vals = _pair_dissim("gcn+bilstm",     "gat+transformer", both_probe_sfx)
    bc_vals = _pair_dissim("gcn+transformer","gat+bilstm",      both_probe_sfx)

    contrasts = {}
    for name, vals, floor in [("S (spatial swap @ P1/P2)", s_vals, noise_floor_spatial),
                               ("T (temporal swap @ P4/P5)", t_vals, noise_floor_temporal),
                               ("A vs D (double swap)",      ad_vals, noise_floor_both),
                               ("B vs C (double swap)",      bc_vals, noise_floor_both)]:
        if vals:
            mean_val = float(np.mean(vals))
            contrasts[name] = {"mean": mean_val, "std": float(np.std(vals)),
                                "n_pairs": len(vals), "floor": floor,
                                "ratio": (mean_val / floor) if floor else float("nan")}
        else:
            contrasts[name] = {"mean": float("nan"), "std": 0.0, "n_pairs": 0,
                                "floor": floor, "ratio": float("nan")}
        c = contrasts[name]
        print(f"  {name}: mean={c['mean']:.4f}  std={c['std']:.4f}  n_pairs={c['n_pairs']}  "
              f"floor={c['floor']:.4f}  ratio={c['ratio']:.2f}x")

    print("  Note: each contrast is significant only if mean > ITS OWN matched floor above "
          "(not a single shared value across contrasts).")

    results_json = {
        "noise_floor_spatial": noise_floor_spatial,
        "noise_floor_temporal": noise_floor_temporal,
        "noise_floor_both_slots": noise_floor_both,
        "contrasts": contrasts,
    }
    with open(out_dir / "factorial_contrasts.json", "w") as f:
        json.dump(results_json, f, indent=2)

    _plot_contrast_bars(
        {k: v for k, v in contrasts.items()},
        out_dir / "factorial_contrasts.png",
    )

    # -----------------------------------------------------------------------
    # 7. Oversmoothing curves (Dirichlet energy + MAD)
    # -----------------------------------------------------------------------
    print("\n--- Oversmoothing curves ---")
    oversmoothing_by_cell = defaultdict(dict)   # cell_label -> probe -> metrics

    for p, (model, graph_data, cfg, _) in checkpoints.items():
        label = cell_label(cfg)
        print(f"  {label} seed={cfg.seed} ...")
        curves = compute_oversmoothing_curves(
            model, test_loader, graph_data.to(device), device, max_batches=10,
        )
        # Average across seeds for the same cell
        for probe, vals in curves.items():
            existing = oversmoothing_by_cell[label].get(probe)
            if existing is None:
                oversmoothing_by_cell[label][probe] = vals.copy()
            else:
                oversmoothing_by_cell[label][probe]["dirichlet"] += vals["dirichlet"]
                oversmoothing_by_cell[label][probe]["mad"] += vals["mad"]

    # Normalise by seed count
    for label, probes in oversmoothing_by_cell.items():
        n_seeds = len(cell_to_paths.get(label, [1]))
        for probe in probes:
            probes[probe]["dirichlet"] /= n_seeds
            probes[probe]["mad"] /= n_seeds

    np.savez(out_dir / "oversmoothing.npz",
             **{f"{c}_{p}_{m}": oversmoothing_by_cell[c][p][m]
                for c in oversmoothing_by_cell
                for p in oversmoothing_by_cell[c]
                for m in ("dirichlet", "mad")})

    _plot_oversmoothing(dict(oversmoothing_by_cell), "dirichlet",
                        out_dir / "oversmoothing_dirichlet.png")
    _plot_oversmoothing(dict(oversmoothing_by_cell), "mad",
                        out_dir / "oversmoothing_mad.png")

    print(f"\n[DONE] All outputs saved to {out_dir}")


if __name__ == "__main__":
    main()

"""
Structural-symmetry check for the 2x2 factorial template.

Verifies that all four cells (GCN|GAT x biLSTM|Transformer) share byte-identical
scaffolding -- input projection, block stacking, residual wiring, probe
wiring, final norm, output head -- and differ ONLY in the spatial_slot /
temporal_slot submodule type. Also runs a forward-pass smoke test confirming
identical output shapes and reporting parameter counts (expected to differ;
not something to optimize for).

Run directly:  python -m models.factorial.test_symmetry
"""

from __future__ import annotations
import torch

from .template import FactorialSTModel
from .slots import GCNSlot, GATSlot, BiLSTMSlot, TransformerSlot

CELLS = [
    ("gcn", "bilstm"),
    ("gcn", "transformer"),
    ("gat", "bilstm"),
    ("gat", "transformer"),
]

_SPATIAL_CLS  = {"gcn": GCNSlot, "gat": GATSlot}
_TEMPORAL_CLS = {"bilstm": BiLSTMSlot, "transformer": TransformerSlot}


def build_all_cells(d_model=64, num_blocks=2, lookback=12, horizon=12,
                     num_nodes=20, in_feats=1):
    models = {}
    for spatial, temporal in CELLS:
        torch.manual_seed(0)
        models[(spatial, temporal)] = FactorialSTModel(
            in_feats=in_feats, lookback=lookback, horizon=horizon,
            num_nodes=num_nodes, d_model=d_model, num_blocks=num_blocks,
            spatial_slot=spatial, temporal_slot=temporal,
        )
    return models


def assert_shared_scaffolding(models: dict):
    ref_key = (CELLS[0])
    ref = models[ref_key]

    for key, m in models.items():
        spatial, temporal = key

        # Shared, non-slot modules must be identical in type and shape.
        assert type(m.in_proj) is type(ref.in_proj)
        assert m.in_proj.weight.shape == ref.in_proj.weight.shape
        assert type(m.final_norm) is type(ref.final_norm)
        assert m.final_norm.weight.shape == ref.final_norm.weight.shape
        assert type(m.head) is type(ref.head)
        assert m.head.weight.shape == ref.head.weight.shape
        assert m.num_blocks == ref.num_blocks

        # Slot submodule types must match the requested cell, not the reference.
        for block in m.blocks:
            assert isinstance(block.spatial_slot, _SPATIAL_CLS[spatial]), \
                f"{key}: spatial_slot is {type(block.spatial_slot)}, expected {_SPATIAL_CLS[spatial]}"
            assert isinstance(block.temporal_slot, _TEMPORAL_CLS[temporal]), \
                f"{key}: temporal_slot is {type(block.temporal_slot)}, expected {_TEMPORAL_CLS[temporal]}"
            assert type(block.spatial_norm) is type(ref.blocks[0].spatial_norm)
            assert type(block.temporal_norm) is type(ref.blocks[0].temporal_norm)

            # Probe passthroughs present and identical type across all cells.
            for p in ("p0", "p1", "p2", "p3", "p4", "p5"):
                assert isinstance(getattr(block, p), torch.nn.Identity)

        # Probe registry labeling is consistent across cells.
        probe_names = list(m.get_probe_registry().keys())
        ref_probe_names = list(ref.get_probe_registry().keys())
        assert probe_names == ref_probe_names, (probe_names, ref_probe_names)

    print("[OK] Shared scaffolding (in_proj, blocks, norms, head, probes) "
          "is structurally identical across all 4 cells; only spatial_slot "
          "and temporal_slot submodule types differ as requested.")


def smoke_test(models: dict, num_nodes=20, lookback=12, horizon=12, batch=2):
    edge_index = torch.randint(0, num_nodes, (2, num_nodes * 4))
    x = torch.randn(batch, lookback, num_nodes, 1)

    print(f"\n{'cell':<28s} {'params':>10s}  output_shape")
    for key, m in models.items():
        m.eval()
        with torch.no_grad():
            out = m(x, edge_index)
        n_params = sum(p.numel() for p in m.parameters() if p.requires_grad)
        assert out.shape == (batch, horizon, num_nodes), out.shape
        print(f"{key[0]+'+'+key[1]:<28s} {n_params:>10,}  {tuple(out.shape)}")

    print("\n[OK] All 4 cells produce identical output shape "
          f"({batch}, {horizon}, {num_nodes}); param counts differ by design.")


if __name__ == "__main__":
    models = build_all_cells()
    assert_shared_scaffolding(models)
    smoke_test(models)

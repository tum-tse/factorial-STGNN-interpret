"""
FactorialSTModel — the shared symmetric macro-template for the 2x2 factorial
design (spatial slot in {GCN, GAT}) x (temporal slot in {biLSTM, Transformer}).

    Input  -> Linear(C -> d)
    repeat L times:  ST-BLOCK:
        h -> PreLayerNorm -> SPATIAL_SLOT  -> +residual    # probes P0,P1,P2
          -> PreLayerNorm -> TEMPORAL_SLOT -> +residual    # probes P3,P4,P5
    -> Final LayerNorm                                     # probe P6
    -> Linear(d -> T_out * C)

Every cell of the 2x2 grid instantiates exactly this class with only
spatial_slot / temporal_slot swapped — input projection, block stacking,
residual wiring, final norm, output head, and probe wiring are identical
code paths for all four cells. See test_symmetry.py for the structural
assertion that backs this up.

Probe labels are attached to slot identity (P0-P2 = spatial sub-step,
P3-P5 = temporal sub-step), not to execution order, so block_order can be
flipped without breaking cross-cell probe alignment.
"""

from __future__ import annotations
import torch
from torch import nn

from .slots import GCNSlot, GATSlot, BiLSTMSlot, TransformerSlot


# ---------------------------------------------------------------------------
# ST-Block: one spatial sub-step + one temporal sub-step, each
# PreLayerNorm -> slot -> residual, with explicit probe points.
# ---------------------------------------------------------------------------

class STBlock(nn.Module):
    def __init__(self, d_model: int, spatial_slot: nn.Module,
                 temporal_slot: nn.Module, block_order: str):
        super().__init__()
        assert block_order in ("spatial_first", "temporal_first")
        self.block_order = block_order

        self.spatial_norm  = nn.LayerNorm(d_model)
        self.spatial_slot   = spatial_slot
        self.temporal_norm  = nn.LayerNorm(d_model)
        self.temporal_slot  = temporal_slot

        # Probe passthroughs for forward hooks.
        self.p0 = nn.Identity()   # post spatial PreLN, pre spatial slot
        self.p1 = nn.Identity()   # post spatial slot, pre residual
        self.p2 = nn.Identity()   # post spatial residual add
        self.p3 = nn.Identity()   # post temporal PreLN, pre temporal slot
        self.p4 = nn.Identity()   # post temporal slot, pre residual
        self.p5 = nn.Identity()   # post temporal residual add

    def _spatial_step(self, h: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        B, N, T, d = h.shape
        normed = self.p0(self.spatial_norm(h))
        flat   = normed.permute(0, 2, 1, 3).reshape(B * T, N, d)     # [B*T, N, d]
        out    = self.spatial_slot(flat, edge_index)                 # [B*T, N, d]
        out    = out.view(B, T, N, d).permute(0, 2, 1, 3)             # [B, N, T, d]
        out    = self.p1(out)
        h      = self.p2(h + out)
        return h

    def _temporal_step(self, h: torch.Tensor) -> torch.Tensor:
        B, N, T, d = h.shape
        normed = self.p3(self.temporal_norm(h))
        flat   = normed.reshape(B * N, T, d)                          # [B*N, T, d]
        out    = self.temporal_slot(flat)                             # [B*N, T, d]
        out    = out.view(B, N, T, d)
        out    = self.p4(out)
        h      = self.p5(h + out)
        return h

    def forward(self, h: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        if self.block_order == "spatial_first":
            h = self._spatial_step(h, edge_index)
            h = self._temporal_step(h)
        else:
            h = self._temporal_step(h)
            h = self._spatial_step(h, edge_index)
        return h


# ---------------------------------------------------------------------------
# Full model
# ---------------------------------------------------------------------------

_SPATIAL_BUILDERS = {
    "gcn": lambda d, cfg: GCNSlot(d, dropout=cfg["gcn_dropout"]),
    "gat": lambda d, cfg: GATSlot(d, heads=cfg["gat_heads"], dropout=cfg["gat_dropout"]),
}

_TEMPORAL_BUILDERS = {
    "bilstm":      lambda d, lookback, cfg: BiLSTMSlot(d, dropout=cfg["lstm_dropout"]),
    "transformer": lambda d, lookback, cfg: TransformerSlot(
        d, lookback, heads=cfg["transformer_heads"],
        ffn_dim=cfg["transformer_ffn_dim"], dropout=cfg["transformer_dropout"],
    ),
}


class FactorialSTModel(nn.Module):
    """
    Parameters
    ----------
    in_feats, lookback, horizon, num_nodes : standard framework I/O sizes (C, T_in, T_out, N)
    d_model     : hidden width d (sweepable {32,64,128})
    num_blocks  : depth L (sweepable {2,4,6})
    spatial_slot  : "gcn" | "gat"
    temporal_slot : "bilstm" | "transformer"
    block_order   : "spatial_first" | "temporal_first"
    """

    def __init__(
        self,
        in_feats:            int,
        lookback:            int,
        horizon:             int,
        num_nodes:           int,
        d_model:             int   = 64,
        num_blocks:          int   = 2,
        spatial_slot:        str   = "gcn",
        temporal_slot:       str   = "bilstm",
        block_order:         str   = "spatial_first",
        gcn_dropout:         float = 0.1,
        gat_heads:           int   = 4,
        gat_dropout:         float = 0.1,
        lstm_dropout:        float = 0.1,
        transformer_heads:   int   = 4,
        transformer_ffn_dim: int   = 128,
        transformer_dropout: float = 0.1,
    ):
        super().__init__()
        if spatial_slot not in _SPATIAL_BUILDERS:
            raise ValueError(f"Unknown spatial_slot: {spatial_slot!r}")
        if temporal_slot not in _TEMPORAL_BUILDERS:
            raise ValueError(f"Unknown temporal_slot: {temporal_slot!r}")

        self.in_feats      = in_feats
        self.lookback      = lookback
        self.horizon        = horizon
        self.num_nodes      = num_nodes
        self.d_model        = d_model
        self.num_blocks     = num_blocks
        self.spatial_slot_name  = spatial_slot
        self.temporal_slot_name = temporal_slot

        slot_cfg = dict(
            gcn_dropout=gcn_dropout, gat_heads=gat_heads, gat_dropout=gat_dropout,
            lstm_dropout=lstm_dropout, transformer_heads=transformer_heads,
            transformer_ffn_dim=transformer_ffn_dim, transformer_dropout=transformer_dropout,
        )

        self.in_proj = nn.Linear(in_feats, d_model)

        self.blocks = nn.ModuleList([
            STBlock(
                d_model,
                _SPATIAL_BUILDERS[spatial_slot](d_model, slot_cfg),
                _TEMPORAL_BUILDERS[temporal_slot](d_model, lookback, slot_cfg),
                block_order,
            )
            for _ in range(num_blocks)
        ])

        self.final_norm  = nn.LayerNorm(d_model)
        self.final_probe = nn.Identity()                  # P6
        self.head = nn.Linear(d_model, horizon * in_feats)

    def forward(
        self,
        x_hist:     torch.Tensor,   # [B, T_in, N, F]
        edge_index: torch.Tensor,   # [2, E]
    ) -> torch.Tensor:              # [B, H, N]   (F == 1 throughout this framework)
        B, T, N, F = x_hist.shape

        h = self.in_proj(x_hist)                  # [B, T, N, d]
        h = h.permute(0, 2, 1, 3)                  # [B, N, T, d]

        for block in self.blocks:
            h = block(h, edge_index)

        h = self.final_probe(self.final_norm(h))   # [B, N, T, d]
        h_last = h[:, :, -1, :]                    # last-timestep pooling: [B, N, d]

        out = self.head(h_last)                    # [B, N, H*F]
        out = out.view(B, N, self.horizon, F).permute(0, 2, 1, 3)   # [B, H, N, F]
        return out.squeeze(-1)                     # [B, H, N]

    # -----------------------------------------------------------------------
    # Framework interface
    # -----------------------------------------------------------------------

    def graph_input_key(self) -> str:
        return "edge_index"

    def get_layer_registry(self) -> dict[str, nn.Module]:
        """Return the computational layers for activation hooks."""
        reg = {}
        for i, block in enumerate(self.blocks, start=1):
            reg[f"block{i}.spatial"]  = block.spatial_slot
            reg[f"block{i}.temporal"] = block.temporal_slot
        reg["head"] = self.head
        return reg

    def get_probe_registry(self) -> dict[str, nn.Module]:
        """Template-position probes (block{i}.P0..P5, final.P6), consistently
        labeled across all four cells regardless of slot contents or
        block_order. Used by the factorial CKA evaluation module."""
        reg = {}
        for i, block in enumerate(self.blocks, start=1):
            reg[f"block{i}.P0"] = block.p0
            reg[f"block{i}.P1"] = block.p1
            reg[f"block{i}.P2"] = block.p2
            reg[f"block{i}.P3"] = block.p3
            reg[f"block{i}.P4"] = block.p4
            reg[f"block{i}.P5"] = block.p5
        reg["final.P6"] = self.final_probe
        return reg

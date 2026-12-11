"""
Interchangeable spatial / temporal slots for the symmetric 2x2 factorial template.

Every slot in a given role (spatial or temporal) shares the same I/O contract,
so swapping GCNSlot <-> GATSlot or BiLSTMSlot <-> TransformerSlot changes only
the aggregation rule inside the slot, never the tensor shapes flowing through
the surrounding ST-Block.

Spatial slots : [B*T, N, d] -> [B*T, N, d]   (consume the same edge_index)
Temporal slots: [B*N, T, d] -> [B*N, T, d]   (see the full window)
"""

from __future__ import annotations
import math

import torch
from torch import nn
from torch_geometric.nn import GCNConv, GATv2Conv


# ---------------------------------------------------------------------------
# Spatial slots
# ---------------------------------------------------------------------------

def _batch_edge_index(edge_index: torch.Tensor, B: int, N: int) -> torch.Tensor:
    """
    Expand a single graph's edge_index to cover B copies of the graph
    stacked into one big graph (what Batch.from_data_list does, but
    without any Python-level Data/Batch object creation overhead).

    edge_index : [2, E]  (node indices in [0, N))
    returns    : [2, B*E] with copy i offset by i*N
    """
    offsets = torch.arange(B, device=edge_index.device) * N    # [B]
    ei = edge_index.unsqueeze(0) + offsets[:, None, None]       # [B, 2, E]
    return ei.permute(1, 0, 2).reshape(2, -1)                   # [2, B*E]


class GCNSlot(nn.Module):
    """Single GCNConv message-passing step."""

    def __init__(self, d_model: int, dropout: float = 0.1):
        super().__init__()
        self.conv = GCNConv(d_model, d_model, add_self_loops=True)
        self.act  = nn.ELU()
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        B, N, d = x.shape
        ei = _batch_edge_index(edge_index, B, N)
        h = self.conv(x.reshape(B * N, d), ei)
        h = self.drop(self.act(h))
        return h.view(B, N, d)


class GATSlot(nn.Module):
    """Single GATv2Conv attention step over the same adjacency as GCNSlot."""

    def __init__(self, d_model: int, heads: int = 4, dropout: float = 0.1):
        super().__init__()
        assert d_model % heads == 0, "d_model must be divisible by heads"
        self.conv = GATv2Conv(
            d_model, d_model // heads, heads=heads,
            concat=True, dropout=dropout, add_self_loops=True,
        )
        self.act  = nn.ELU()
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        B, N, d = x.shape
        ei = _batch_edge_index(edge_index, B, N)
        h = self.conv(x.reshape(B * N, d), ei)
        h = self.drop(self.act(h))
        return h.view(B, N, d)


# ---------------------------------------------------------------------------
# Temporal slots
# ---------------------------------------------------------------------------

class BiLSTMSlot(nn.Module):
    """Single bidirectional LSTM step (recurrent inductive bias)."""

    def __init__(self, d_model: int, dropout: float = 0.1):
        super().__init__()
        assert d_model % 2 == 0, "d_model must be even for bidirectional concat"
        self.lstm = nn.LSTM(d_model, d_model // 2, num_layers=1,
                            batch_first=True, bidirectional=True)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:   # [B*N, T, d]
        h, _ = self.lstm(x)
        return self.drop(h)


class _SinusoidalPositionalEncoding(nn.Module):
    """Fixed sin/cos positional encoding (Vaswani et al., 2017)."""

    def __init__(self, d_model: int, max_len: int):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1).float()
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:   # [*, T, d]
        T = x.shape[-2]
        return x + self.pe[:T]


class TransformerSlot(nn.Module):
    """
    Single Transformer-encoder self-attention step (attention inductive bias),
    with fixed sinusoidal positional encoding since the window has no other
    notion of timestep order once it's flattened to [B*N, T, d].
    """

    def __init__(self, d_model: int, max_len: int, heads: int = 4,
                 ffn_dim: int = 128, dropout: float = 0.1):
        super().__init__()
        self.pos_enc = _SinusoidalPositionalEncoding(d_model, max_len)
        self.layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=heads, dim_feedforward=ffn_dim,
            dropout=dropout, batch_first=True, norm_first=True,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:   # [B*N, T, d]
        x = self.pos_enc(x)
        return self.layer(x)

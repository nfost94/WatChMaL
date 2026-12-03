import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from watchmal.model.cherp_blocked import make_norm
'''
HitTransformer: a plain transformer over the hits. Each event is one sequence, its CLS token followed by its hits, and every
layer is full self-attention within the event (hits attend hits and the CLS, the CLS attends the hits) plus an MLP, pre-norm.
No latent tokens. The head reads the CLS.

Encoder input as CheRPFourierPrePool: each hit's features (time, charge, x, y, z), then sin/cos(2^k pi x) of its min-max
normalised position for k < pos_fourier_bands and sin/cos(2^k pi t) of its normalised time for k < time_fourier_bands. No
other position encoding: the hits are a set, their positions are in the features. Optional global hint (n_hits and
event_total_charge into the CLS) as CheRP.

Layout: the hits stay a flat list (PyG batches are sorted by event); one CLS row is inserted at the start of each event's
segment, so the sequence is (N + B, hidden) with offsets cumsum(n_hits + 1). No padding. The attention is the varlen flash
kernel, torch.ops.aten._flash_attention_forward, on the flat (N + B, heads, head_dim) q, k, v with those offsets as the
cumulative sequence lengths (int32): the softmax of each row is over its own event only. Its backward to q, k and v is
registered in torch's derivatives.yaml. It is called directly, not through F.scaled_dot_product_attention on jagged nested
tensors: in torch 2.2 the jagged path runs the kernel on NestedTensor.values(), which is the detached buffer, so no gradient
reaches q, k and v (found as unused parameters under DDP). The op is private API (aten._*), so a torch upgrade can change its
signature. Flash needs half precision, a head dim that is a multiple of 8 and <= 256, no zero-length sequence (the CLS rules
that out here) and sm80+; q, k and v are cast to bfloat16 for it (the graph engines run in float32), everything else is
float32. No mask or bias input.

Cost: the attention is about 4 n^2 hidden FLOPs per layer per event forward, so it grows as the square of the event's hits;
flash never holds the n x n weights, so memory stays O(N hidden).
'''


def sequence_layout(batch, num_events):
    """
    The CLS-plus-hits sequences of a batch whose hits are sorted by event.
    Returns hit_pos (N,), the row of each hit; cls_pos (B,), the row of each event's CLS; cu_seqlens (B + 1,) int32, the
    start of each sequence and the total (the kernel's cumulative lengths); max_len, the longest sequence (int).
    """
    counts     = torch.bincount(batch, minlength=num_events)
    lengths    = counts + 1
    offsets    = F.pad(torch.cumsum(lengths, 0), (1, 0))
    cls_pos    = offsets[:-1]
    hit_pos    = torch.arange(batch.numel(), device=batch.device) + batch + 1
    cu_seqlens = offsets.to(torch.int32)
    max_len    = int(lengths.max())   ##the one host sync, shared by every layer
    return hit_pos, cls_pos, cu_seqlens, max_len


class HitAttentionBlock(nn.Module):
    """Pre-norm self-attention within each event's sequence, then an MLP."""
    def __init__(self, hidden_channels, num_heads, dropout=0.0, norm_type='layernorm'):
        super().__init__()
        assert hidden_channels % num_heads == 0
        assert (hidden_channels // num_heads) % 8 == 0 and hidden_channels // num_heads <= 256, \
            "flash needs a head dim that is a multiple of 8 and <= 256"
        self.hidden    = hidden_channels
        self.num_heads = num_heads
        self.head_dim  = hidden_channels // num_heads
        self.dropout   = dropout
        self.norm1 = make_norm(norm_type, hidden_channels)
        self.qkv   = nn.Linear(hidden_channels, 3 * hidden_channels, bias=False)
        self.out   = nn.Linear(hidden_channels, hidden_channels)
        self.norm2 = make_norm(norm_type, hidden_channels)
        self.mlp = nn.Sequential(
            nn.Linear(hidden_channels, hidden_channels * 2),
            nn.GELU(),
            nn.Linear(hidden_channels * 2, hidden_channels),
            nn.Dropout(p=dropout),
        )

    def forward(self, x, cu_seqlens, max_len):
        # x: (N + B, hidden), the sequences one after another
        rows = x.size(0)
        qkv = self.qkv(self.norm1(x)).view(rows, 3, self.num_heads, self.head_dim)
        q, k, v = (qkv[:, i].to(torch.bfloat16).contiguous() for i in range(3))   # (rows, heads, head_dim) each
        ## varlen flash over the sequences; the kernel always applies dropout_p, so it is 0 outside training
        attn = torch.ops.aten._flash_attention_forward(
            q, k, v, cu_seqlens, cu_seqlens, max_len, max_len,
            self.dropout if self.training else 0.0, False, False, scale=1.0 / math.sqrt(self.head_dim))[0]
        attn = attn.reshape(rows, self.hidden).to(x.dtype)
        x = x + self.out(attn)
        return x + self.mlp(self.norm2(x))


class HitTransformer(nn.Module):
    def __init__(
        self,
        in_channels,
        hidden_channels,
        out_channels,
        num_layers=4,
        num_heads=8,
        pos_fourier_bands=8, ##sin/cos(2^k pi x), k < bands, per position axis appended to the encoder input (6 * bands)
        pos_cols=(2, 3, 4), ##columns of data.x holding the normalised x, y, z
        time_fourier_bands=11, ##sin/cos(2^k pi t), k < bands, of the normalised hit time (2 * bands)
        time_col=0, ##column of data.x holding the normalised hit time
        use_nhits=False,
        use_event_total_charge=False,
        dropout=0.0, ##dropout on the attention weights and the MLP
        norm_type='layernorm', ##every norm: 'layernorm' or 'dyt'
    ):
        super().__init__()
        self.hidden_channels        = hidden_channels
        self.num_layers             = num_layers
        self.use_nhits              = use_nhits
        self.use_event_total_charge = use_event_total_charge
        self.use_global_token       = use_nhits or use_event_total_charge
        self.pos_fourier_bands      = pos_fourier_bands
        self.pos_cols               = list(pos_cols)
        self.time_fourier_bands     = time_fourier_bands
        self.time_col               = time_col

        self.cls_token = nn.Parameter(torch.zeros(1, hidden_channels))
        nn.init.normal_(self.cls_token, std=0.02)
        if self.use_global_token:
            global_dim = int(use_nhits) + int(use_event_total_charge)
            self.global_token_proj = nn.Linear(global_dim, hidden_channels)

        ## hit encoder for the PMT features + their position and time Fourier features (CheRPFourierPrePool's)
        self.encoder = nn.Sequential(
                nn.Linear(in_channels + 6 * pos_fourier_bands + 2 * time_fourier_bands, hidden_channels),
                nn.GELU(),
                make_norm(norm_type, hidden_channels),
                nn.Linear(hidden_channels, hidden_channels))

        self.layers = nn.ModuleList([
            HitAttentionBlock(hidden_channels, num_heads, dropout, norm_type=norm_type)
            for _ in range(num_layers)
        ])

        ## head on the CLS; its norm is the final norm of the pre-norm stream
        self.head = nn.Sequential(
                make_norm(norm_type, hidden_channels),
                nn.Linear(hidden_channels, hidden_channels),
                nn.ReLU(),
                nn.Linear(hidden_channels, out_channels, bias=True))

    def get_cls(self, data, batch_size, device):
        cls = self.cls_token.expand(batch_size, -1)
        if self.use_global_token:
            feats = []
            if self.use_nhits:
                feats.append(data.n_hits.unsqueeze(1))
            if self.use_event_total_charge:
                feats.append(data.event_total_charge.unsqueeze(1))
            global_input = torch.cat(feats, dim=1).to(device).float()
            cls = cls + self.global_token_proj(global_input)
        return cls

    def forward(self, data):
        x, batch   = data.x, data.batch
        batch_size = data.num_graphs
        ## Encode hits from data inputs and the Fourier features of their positions and times
        freqs = math.pi * 2.0 ** torch.arange(self.pos_fourier_bands, device=x.device, dtype=x.dtype)
        angles = x[:, self.pos_cols].unsqueeze(-1) * freqs                      # (N, 3, bands)
        fourier = torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1).flatten(1)
        time_freqs = math.pi * 2.0 ** torch.arange(self.time_fourier_bands, device=x.device, dtype=x.dtype)
        time_angles = x[:, self.time_col:self.time_col + 1] * time_freqs        # (N, time bands)
        time_fourier = torch.cat([torch.sin(time_angles), torch.cos(time_angles)], dim=-1)
        nodes = self.encoder(torch.cat([x, fourier, time_fourier], dim=1))

        ## CLS + hits per event, one flat sequence buffer
        hit_pos, cls_pos, cu_seqlens, max_len = sequence_layout(batch, batch_size)
        cls = self.get_cls(data, batch_size, x.device)
        seq = nodes.new_zeros((nodes.size(0) + batch_size, self.hidden_channels))
        seq = seq.index_copy(0, hit_pos, nodes).index_copy(0, cls_pos, cls.to(nodes.dtype))

        for layer in self.layers:
            seq = layer(seq, cu_seqlens, max_len)

        return self.head(seq[cls_pos])

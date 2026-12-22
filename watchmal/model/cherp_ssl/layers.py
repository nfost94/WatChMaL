"""
The shared layers of the track models (track_ssl.py): the norm, token blocks, the blocked layout, the plain n2t and t2n
attention, Fourier features, and two small helpers. One configuration throughout: pre-norm, DyT, no dropout.

- DynamicTanh: the norm.
- TokenTransformerBlock (t2t): self-attention over an event's tokens, then an MLP.
- block_layout / to_heads: the blocked layout (each event's rows in blocks of block_size, the last one padded).
- AttentionLayer (n2t): each token takes the softmax average of the values over its event's valid rows, with each head's
  logsumexp of its scores as an extra input.
- DenseTokenAttentionLayer (t2n): every row reads its event's tokens.
- position_fourier / time_fourier: sin/cos(2^k pi v), k < bands, of the normalised positions and time.
- _zero_linear (a Linear starting at 0), _log1mexp (log(1 - e^-x), stable).
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

DYT_ALPHA_INIT = 0.5   # DyT's default (Zhu et al., "Transformers without Normalization", arXiv:2503.10622)


class DynamicTanh(nn.Module):
    """DyT, in place of nn.LayerNorm(hidden_channels): weight * tanh(alpha * x) + bias, alpha a learned scalar."""
    def __init__(self, hidden_channels, alpha_init=DYT_ALPHA_INIT):
        super().__init__()
        self.alpha  = nn.Parameter(torch.full((1,), alpha_init))
        self.weight = nn.Parameter(torch.ones(hidden_channels))
        self.bias   = nn.Parameter(torch.zeros(hidden_channels))

    def forward(self, x):
        return torch.tanh(self.alpha * x) * self.weight + self.bias


class TokenTransformerBlock(nn.Module):
    """t2t: self-attention over an event's tokens, then an MLP; pre-norm, residual."""
    def __init__(self, hidden_channels, num_heads):
        super().__init__()
        self.attn = nn.MultiheadAttention(hidden_channels, num_heads, batch_first=True)
        self.mlp = nn.Sequential(
            nn.Linear(hidden_channels, hidden_channels * 2),
            nn.GELU(),
            nn.Linear(hidden_channels * 2, hidden_channels),
        )
        self.norm1 = DynamicTanh(hidden_channels)
        self.norm2 = DynamicTanh(hidden_channels)

    def forward(self, x):
        h = self.norm1(x)
        attn_out, _ = self.attn(h, h, h)
        x = x + attn_out
        return x + self.mlp(self.norm2(x))


def block_layout(batch, num_events, block_size):
    """
    The blocked layout of a batch whose hits are sorted by event (PyG batches are): each event's hits are cut into blocks
    of block_size consecutive hits and the last block of an event is padded with empty slots.
    Returns slot (N,), the row of the (blocks * block_size) layout that each hit goes to; block_event (blocks,), the event
    of each block; valid (blocks, block_size), False on the padded slots.
    """
    counts      = torch.bincount(batch, minlength=num_events)
    n_blocks    = (counts + block_size - 1) // block_size
    block_start = torch.cumsum(n_blocks, 0) - n_blocks
    hit_start   = torch.cumsum(counts, 0) - counts
    slot        = block_start[batch] * block_size + torch.arange(batch.numel(), device=batch.device) - hit_start[batch]
    num_blocks  = int(n_blocks.sum())   ##the one host sync of the layout, shared by every layer
    block_event = torch.repeat_interleave(torch.arange(num_events, device=batch.device), n_blocks, output_size=num_blocks)
    valid       = torch.zeros(num_blocks * block_size, dtype=torch.bool, device=batch.device)
    valid[slot] = True
    return slot, block_event, valid.view(num_blocks, block_size)


def to_heads(x, num_blocks, num_heads, head_dim):
    """(blocks * block_size, hidden) -> (blocks, heads, block_size, head_dim), contiguous: the layout of the batched matmuls"""
    return x.view(num_blocks, -1, num_heads, head_dim).permute(0, 2, 1, 3).contiguous()


class DenseTokenLayerCore(nn.Module):
    """t2n, per block: every row attends the tokens of its own event (compiled by DenseTokenAttentionLayer)."""
    def __init__(self, hidden_channels, num_heads, scale):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = hidden_channels // num_heads
        self.scale = scale

    def forward(self, Q_hm, K, V, block_event, valid, query_x, mlp_query, mlp_weight1, mlp_bias1, mlp_weight2, mlp_bias2):
        # Q_hm: (blocks, heads, block_size, head_dim); K, V: (batch_size, tokens, heads, head_dim)
        K_b = K[block_event].permute(0, 2, 3, 1)   # (blocks, heads, head_dim, tokens)
        V_b = V[block_event].permute(0, 2, 1, 3)   # (blocks, heads, tokens, head_dim)

        attn_weights = F.softmax(torch.matmul(Q_hm, K_b) / self.scale, dim=-1)   # (blocks, heads, block_size, tokens)
        agg = torch.matmul(attn_weights, V_b)                        # (blocks, heads, block_size, head_dim)
        agg = agg.permute(0, 2, 1, 3).reshape(query_x.size(0), -1)   # (blocks * block_size, hidden)

        ##the padded slots are never updated
        received = (agg.abs().sum(dim=-1, keepdim=True) > 0) & valid.view(-1, 1)

        combined = torch.cat([mlp_query, agg], dim=-1)
        x_out = F.linear(F.gelu(F.linear(combined, mlp_weight1, mlp_bias1)), mlp_weight2, mlp_bias2)
        return torch.where(received, query_x + x_out, query_x)


class DenseTokenAttentionLayer(nn.Module):
    """t2n on the blocked row states: every row reads its event's tokens; pre-norm, residual."""
    def __init__(self, hidden_channels, num_heads, use_compile=True):
        super().__init__()
        assert hidden_channels % num_heads == 0
        self.num_heads = num_heads
        self.head_dim  = hidden_channels // num_heads
        core = DenseTokenLayerCore(hidden_channels, num_heads, math.sqrt(self.head_dim))
        self.core = torch.compile(core) if use_compile else core
        self.q_proj = nn.Linear(hidden_channels, hidden_channels, bias=False)
        self.k_proj = nn.Linear(hidden_channels, hidden_channels, bias=False)
        self.v_proj = nn.Linear(hidden_channels, hidden_channels, bias=False)
        self.mlp_l1 = nn.Linear(2 * hidden_channels, hidden_channels)
        self.mlp_l2 = nn.Linear(hidden_channels, hidden_channels)
        self.norm_q  = DynamicTanh(hidden_channels)
        self.norm_kv = DynamicTanh(hidden_channels)

    def forward(self, query_x, kv_tokens, valid, block_event):
        """query_x (blocks * block_size, hidden) the blocked row states; kv_tokens (batch_size, num_tokens, hidden)."""
        num_blocks = valid.size(0)
        batch_size, num_tokens, _ = kv_tokens.shape
        mlp_query = self.norm_q(query_x)
        kv_in     = self.norm_kv(kv_tokens)
        Q_hm = to_heads(self.q_proj(mlp_query), num_blocks, self.num_heads, self.head_dim)
        K = self.k_proj(kv_in).view(batch_size, num_tokens, self.num_heads, self.head_dim)
        V = self.v_proj(kv_in).view(batch_size, num_tokens, self.num_heads, self.head_dim)
        return self.core(Q_hm, K, V, block_event, valid, query_x, mlp_query,
                         self.mlp_l1.weight, self.mlp_l1.bias, self.mlp_l2.weight, self.mlp_l2.bias)


class CompiledLayerCore(nn.Module):
    """n2t, per block: the softmax average of the values over all the rows of an event, in pieces (compiled by
    AttentionLayer)."""
    def __init__(self, hidden_channels, num_heads, scale):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = hidden_channels // num_heads
        self.scale = scale

    def forward(self, Q, K_hm, V_hm, valid, block_event, num_events, num_special_tokens, query_x, mlp_query,
                mlp_weight1, mlp_bias1, mlp_weight2, mlp_bias2):
        # Q: (num_events, latent tokens, heads, head_dim), special tokens excluded; K_hm, V_hm: (blocks, heads, block_size, head_dim)
        Q_b = Q[block_event].permute(0, 2, 1, 3)                                    # (blocks, heads, tokens, head_dim)
        scores = (torch.matmul(Q_b, K_hm.transpose(-1, -2)) / self.scale).float()   # (blocks, heads, tokens, block_size)
        scores = scores.masked_fill(~valid[:, None, None, :], float('-inf'))

        ##softmax in pieces: the event's max is only a stabilising shift, so no gradient goes through it
        block_max = scores.detach().amax(dim=-1)                                    # (blocks, heads, tokens)
        event_max = torch.full((num_events,) + block_max.shape[1:], float('-inf'), device=scores.device, dtype=scores.dtype)
        event_max = event_max.scatter_reduce(0, block_event[:, None, None].expand_as(block_max), block_max, 'amax')
        weights   = torch.exp(scores - event_max[block_event].unsqueeze(-1))        # 0 on the padded slots
        block_sum = weights.sum(dim=-1)                                             # (blocks, heads, tokens)

        block_acc = torch.matmul(weights.to(V_hm.dtype), V_hm).float()              # (blocks, heads, tokens, head_dim)
        event_sum = block_sum.new_zeros((num_events,) + block_sum.shape[1:]).index_add(0, block_event, block_sum)
        event_acc = block_acc.new_zeros((num_events,) + block_acc.shape[1:]).index_add(0, block_event, block_acc)
        ##an event without hits keeps 0 here
        token_agg = (event_acc / event_sum.clamp_min(1e-30).unsqueeze(-1)).to(query_x.dtype)   # (events, heads, tokens, head_dim)
        token_agg = token_agg.permute(0, 2, 1, 3).reshape(num_events, -1, self.num_heads * self.head_dim)
        ##the special tokens (the registers) read no hits
        agg = torch.cat([token_agg.new_zeros((num_events, num_special_tokens, token_agg.size(-1))), token_agg], dim=1)
        agg = agg.reshape(query_x.size(0), -1)

        received = agg.abs().sum(dim=-1, keepdim=True) > 0

        ##the logsumexp of each head's scores over the event's hits (= log n_hits + log mean exp(score)), the normaliser the
        ##softmax average divides out, as one extra input per head. The detached event_max is exact: the gradient through
        ##it cancels. An event without hits gets 0.
        has_hits = event_sum > 0
        lse = torch.where(has_hits, event_max, torch.zeros_like(event_max)) \
            + torch.log(torch.where(has_hits, event_sum, torch.ones_like(event_sum)))   # (events, heads, tokens)
        lse = lse.permute(0, 2, 1).to(query_x.dtype)                                    # (events, tokens, heads)
        lse = torch.cat([lse.new_zeros((num_events, num_special_tokens, self.num_heads)), lse], dim=1)
        combined = torch.cat([mlp_query, agg, lse.reshape(query_x.size(0), -1)], dim=-1)
        x_out = F.linear(F.gelu(F.linear(combined, mlp_weight1, mlp_bias1)), mlp_weight2, mlp_bias2)
        return torch.where(received, query_x + x_out, query_x)


class AttentionLayer(nn.Module):
    """n2t on the blocked row states: each latent token reads its event's valid rows; pre-norm, residual."""
    def __init__(self, hidden_channels, num_heads, use_compile=True):
        super().__init__()
        assert hidden_channels % num_heads == 0
        self.num_heads = num_heads
        self.head_dim  = hidden_channels // num_heads
        core = CompiledLayerCore(hidden_channels, num_heads, math.sqrt(self.head_dim))
        self.core = torch.compile(core) if use_compile else core
        self.q_proj = nn.Linear(hidden_channels, hidden_channels, bias=False)
        self.k_proj = nn.Linear(hidden_channels, hidden_channels, bias=False)
        self.v_proj = nn.Linear(hidden_channels, hidden_channels, bias=False)
        self.mlp_l1 = nn.Linear(2 * hidden_channels + num_heads, hidden_channels)
        self.mlp_l2 = nn.Linear(hidden_channels, hidden_channels)
        self.norm_q  = DynamicTanh(hidden_channels)
        self.norm_kv = DynamicTanh(hidden_channels)

    def forward(self, query_x, kv_x, valid, block_event, batch_size, num_special_tokens):
        """query_x (batch_size * total_tokens, hidden), the special and latent tokens of each event; kv_x
        (blocks * block_size, hidden), the blocked row states."""
        num_blocks = valid.size(0)
        mlp_query = self.norm_q(query_x)
        kv_in     = self.norm_kv(kv_x)
        ##the latent tokens' queries; the special tokens (the registers) read no hits
        Q = self.q_proj(mlp_query).view(batch_size, -1, self.num_heads, self.head_dim)[:, num_special_tokens:]
        K_hm = to_heads(self.k_proj(kv_in), num_blocks, self.num_heads, self.head_dim)
        V_hm = to_heads(self.v_proj(kv_in), num_blocks, self.num_heads, self.head_dim)
        return self.core(Q, K_hm, V_hm, valid, block_event, batch_size, num_special_tokens, query_x, mlp_query,
                         self.mlp_l1.weight, self.mlp_l1.bias, self.mlp_l2.weight, self.mlp_l2.bias)


def position_fourier(x, pos_cols, bands):
    """(N, 6 * bands): per position axis, sin(2^k pi v) for k < bands, then cos(2^k pi v)."""
    freqs = math.pi * 2.0 ** torch.arange(bands, device=x.device, dtype=x.dtype)
    angles = x[:, pos_cols].unsqueeze(-1) * freqs                               # (N, 3, bands)
    return torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1).flatten(1)


def time_fourier(x, time_col, bands):
    """(N, 2 * bands): sin(2^k pi t) for k < bands, then cos(2^k pi t), of the normalised time."""
    freqs = math.pi * 2.0 ** torch.arange(bands, device=x.device, dtype=x.dtype)
    angles = x[:, time_col:time_col + 1] * freqs                                # (N, bands)
    return torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)


def _zero_linear(in_dim, out_dim):
    layer = nn.Linear(in_dim, out_dim)
    nn.init.zeros_(layer.weight)
    nn.init.zeros_(layer.bias)
    return layer


def _log1mexp(x):
    """log(1 - exp(-x)) for x > 0, stable at both ends. Each branch only sees its own range of x, so the branch torch.where
    drops never makes an inf (whose zero gradient would still give NaN)."""
    cut = math.log(2.0)
    small = x < cut
    x_small = torch.where(small, x, torch.full_like(x, cut)).clamp_min(1e-30)
    x_large = torch.where(small, torch.full_like(x, cut), x)
    return torch.where(small, torch.log(-torch.expm1(-x_small)), torch.log1p(-torch.exp(-x_large)))

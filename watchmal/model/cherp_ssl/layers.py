"""
The shared layers of the CheRP SSL track models (track_ssl.py): norms, token blocks, the blocked layout, the plain n2t and
t2n, Fourier features, and two small helpers.

- DynamicTanh / make_norm / _post_norm: the norms ('layernorm' or 'dyt').
- TokenTransformerBlock (t2t): self-attention over an event's tokens, then an MLP.
- block_layout / to_heads: the blocked layout (each event's rows in blocks of block_size, the last one padded).
- AttentionLayer (n2t): each token takes the softmax average of the values over its event's valid rows.
- DenseTokenAttentionLayer (t2n): every row reads its event's tokens, with a residual.
- position_fourier / time_fourier: sin/cos(2^k pi v), k < bands, of the normalised positions and time.
- _zero_linear (a Linear starting at 0), _log1mexp (log(1 - e^-x), stable).
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

DYT_ALPHA_INIT = 0.5   # the paper's default (and OmniLearned's)


class DynamicTanh(nn.Module):
    """DyT, in place of nn.LayerNorm(hidden_channels): weight * tanh(alpha * x) + bias, alpha a learned scalar."""
    def __init__(self, hidden_channels, alpha_init=DYT_ALPHA_INIT):
        super().__init__()
        self.alpha  = nn.Parameter(torch.full((1,), alpha_init))
        self.weight = nn.Parameter(torch.ones(hidden_channels))
        self.bias   = nn.Parameter(torch.zeros(hidden_channels))

    def forward(self, x):
        return torch.tanh(self.alpha * x) * self.weight + self.bias


def make_norm(norm_type, hidden_channels):
    """The model's norm: 'layernorm' or 'dyt'."""
    if norm_type == 'layernorm':
        return nn.LayerNorm(hidden_channels)
    if norm_type == 'dyt':
        return DynamicTanh(hidden_channels)
    raise ValueError(f"norm_type must be 'layernorm' or 'dyt', not {norm_type!r}")


def _post_norm(x, norm_alpha, norm_weight, norm_bias):
    # the norm's forward on parameters passed in, for the compiled cores: DynamicTanh has an alpha, LayerNorm none
    if norm_alpha is not None:
        return torch.tanh(norm_alpha * x) * norm_weight + norm_bias
    return F.layer_norm(x, (x.size(-1),), norm_weight, norm_bias)


##Latent Transformer Block (t2t) for the latent tokens; can be shared across all layers or not
class TokenTransformerBlock(nn.Module):
    def __init__(self, hidden_channels, num_heads, dropout=0.0, pre_norm=False, norm_type='layernorm'):
        super().__init__()
        self.pre_norm = pre_norm
        self.attn = nn.MultiheadAttention(
            hidden_channels, num_heads, dropout=dropout, batch_first=True
        )
        self.mlp = nn.Sequential(
            nn.Linear(hidden_channels, hidden_channels * 2),
            nn.GELU(),
            nn.Linear(hidden_channels * 2, hidden_channels),
            nn.Dropout(p=dropout),
        )
        self.norm1 = make_norm(norm_type, hidden_channels)
        self.norm2 = make_norm(norm_type, hidden_channels)

    def forward(self, x):
        if self.pre_norm:
            h = self.norm1(x)
            attn_out, _ = self.attn(h, h, h)
            x = x + attn_out
            return x + self.mlp(self.norm2(x))
        attn_out, _ = self.attn(x, x, x)
        x = self.norm1(x + attn_out)
        return self.norm2(x + self.mlp(x))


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


# Dense token -> node core (t2n), per block: every hit attends the tokens of its own event
class DenseTokenLayerCore(nn.Module):
    def __init__(self, hidden_channels, num_heads, scale, dropout, pre_norm=False):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = hidden_channels // num_heads
        self.scale = scale
        self.dropout = dropout
        self.pre_norm = pre_norm

    def forward(self, Q_hm, K, V, block_event, valid, query_x, mlp_query,
                mlp_weight1, mlp_bias1, mlp_weight2, mlp_bias2,
                norm_alpha, norm_weight, norm_bias):
        # Q_hm: (blocks, heads, block_size, head_dim); K, V: (batch_size, tokens, heads, head_dim)
        K_b = K[block_event].permute(0, 2, 3, 1)   # (blocks, heads, head_dim, tokens)
        V_b = V[block_event].permute(0, 2, 1, 3)   # (blocks, heads, tokens, head_dim)

        attn_weights = F.softmax(torch.matmul(Q_hm, K_b) / self.scale, dim=-1)   # (blocks, heads, block_size, tokens)

        if self.training and self.dropout > 0:
            attn_weights = F.dropout(attn_weights, p=self.dropout)

        agg = torch.matmul(attn_weights, V_b)                        # (blocks, heads, block_size, head_dim)
        agg = agg.permute(0, 2, 1, 3).reshape(query_x.size(0), -1)   # (blocks * block_size, hidden)

        ##the padded slots are never updated
        received = (agg.abs().sum(dim=-1, keepdim=True) > 0) & valid.view(-1, 1)

        combined = torch.cat([mlp_query, agg], dim=-1)
        x_out     = F.linear(combined, mlp_weight1, mlp_bias1)
        x_out     = F.gelu(x_out)
        x_out     = F.linear(x_out, mlp_weight2, mlp_bias2)

        if self.training and self.dropout > 0:
            x_out = F.dropout(x_out, p=self.dropout)

        if self.pre_norm:
            out = torch.where(received, query_x + x_out, query_x)
        else:
            normed = _post_norm(query_x + x_out, norm_alpha, norm_weight, norm_bias)
            out = torch.where(received, normed, query_x)
        return out

## For dense latent token -> node attention (fixed tokens per node), on the blocked hit states
class DenseTokenAttentionLayer(nn.Module):
    def __init__(self, hidden_channels, num_heads=4, dropout=0.0, pre_norm=False, use_compile=True,
                 norm_type='layernorm'):
        super().__init__()
        assert hidden_channels % num_heads == 0
        self.hidden    = hidden_channels
        self.num_heads = num_heads
        self.head_dim  = hidden_channels // num_heads
        self.scale     = math.sqrt(self.head_dim)
        self.dropout   = dropout
        self.pre_norm  = pre_norm
        core = DenseTokenLayerCore(hidden_channels, num_heads, self.scale, dropout, pre_norm)
        self.core = torch.compile(core) if use_compile else core
        self.q_proj = nn.Linear(hidden_channels, hidden_channels, bias=False)
        self.k_proj = nn.Linear(hidden_channels, hidden_channels, bias=False)
        self.v_proj = nn.Linear(hidden_channels, hidden_channels, bias=False)
        self.mlp_l1 = nn.Linear(2 * hidden_channels, hidden_channels)
        self.mlp_l2 = nn.Linear(hidden_channels, hidden_channels)
        if pre_norm:
            self.norm_q  = make_norm(norm_type, hidden_channels)
            self.norm_kv = make_norm(norm_type, hidden_channels)
        else:
            self.norm = make_norm(norm_type, hidden_channels)

    def forward(self, query_x, kv_tokens, valid, block_event):
        # query_x: (blocks * block_size, hidden) the blocked hit states; kv_tokens: (batch_size, num_tokens, hidden)
        num_blocks = valid.size(0)
        batch_size, num_tokens, _ = kv_tokens.shape

        if self.pre_norm:
            mlp_query = self.norm_q(query_x)
            kv_in     = self.norm_kv(kv_tokens)
            norm_alpha, norm_weight, norm_bias = None, None, None
        else:
            mlp_query = query_x
            kv_in     = kv_tokens
            norm_alpha, norm_weight, norm_bias = getattr(self.norm, 'alpha', None), self.norm.weight, self.norm.bias

        Q_hm = to_heads(self.q_proj(mlp_query), num_blocks, self.num_heads, self.head_dim)
        K = self.k_proj(kv_in).view(batch_size, num_tokens, self.num_heads, self.head_dim)
        V = self.v_proj(kv_in).view(batch_size, num_tokens, self.num_heads, self.head_dim)

        out = self.core(
            Q_hm, K, V, block_event, valid, query_x, mlp_query,
            self.mlp_l1.weight, self.mlp_l1.bias,
            self.mlp_l2.weight, self.mlp_l2.bias,
            norm_alpha, norm_weight, norm_bias,
        )

        return out

# Node -> token core (n2t), per block: the softmax average of the values over all the hits of an event, in pieces
class CompiledLayerCore(nn.Module):
    def __init__(self, hidden_channels, num_heads, scale, dropout, pre_norm=False, count_feature=False):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = hidden_channels // num_heads
        self.scale = scale
        self.dropout = dropout
        self.pre_norm = pre_norm
        self.count_feature = count_feature

    def forward(self, Q, K_hm, V_hm, valid, block_event, num_events, num_special_tokens, query_x, mlp_query,
                mlp_weight1, mlp_bias1, mlp_weight2, mlp_bias2,
                norm_alpha, norm_weight, norm_bias):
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

        if self.training and self.dropout > 0:
            weights = F.dropout(weights, p=self.dropout)   ##on the normalised weights, as the pieces are added up below

        block_acc = torch.matmul(weights.to(V_hm.dtype), V_hm).float()              # (blocks, heads, tokens, head_dim)
        event_sum = block_sum.new_zeros((num_events,) + block_sum.shape[1:]).index_add(0, block_event, block_sum)
        event_acc = block_acc.new_zeros((num_events,) + block_acc.shape[1:]).index_add(0, block_event, block_acc)
        ##an event without hits keeps 0 here
        token_agg = (event_acc / event_sum.clamp_min(1e-30).unsqueeze(-1)).to(query_x.dtype)   # (events, heads, tokens, head_dim)
        token_agg = token_agg.permute(0, 2, 1, 3).reshape(num_events, -1, self.num_heads * self.head_dim)
        ##special tokens (none in this model since the CLS was removed) have no hits
        agg = torch.cat([token_agg.new_zeros((num_events, num_special_tokens, token_agg.size(-1))), token_agg], dim=1)
        agg = agg.reshape(query_x.size(0), -1)

        received = agg.abs().sum(dim=-1, keepdim=True) > 0

        if self.count_feature:
            ##the logsumexp of each head's scores over the event's hits (= log n_hits + log mean exp(score)), the
            ##normaliser the softmax average divides out, as one extra input per head. The detached event_max is exact:
            ##the gradient through it cancels. An event without hits gets 0.
            has_hits = event_sum > 0
            lse = torch.where(has_hits, event_max, torch.zeros_like(event_max)) \
                + torch.log(torch.where(has_hits, event_sum, torch.ones_like(event_sum)))   # (events, heads, tokens)
            lse = lse.permute(0, 2, 1).to(query_x.dtype)                                    # (events, tokens, heads)
            lse = torch.cat([lse.new_zeros((num_events, num_special_tokens, self.num_heads)), lse], dim=1)
            combined = torch.cat([mlp_query, agg, lse.reshape(query_x.size(0), -1)], dim=-1)
        else:
            combined = torch.cat([mlp_query, agg], dim=-1)
        x_out     = F.linear(combined, mlp_weight1, mlp_bias1)
        x_out     = F.gelu(x_out)
        x_out     = F.linear(x_out, mlp_weight2, mlp_bias2)

        if self.training and self.dropout > 0:
            x_out = F.dropout(x_out, p=self.dropout)

        if self.pre_norm:
            out = torch.where(received, query_x + x_out, query_x)
        else:
            normed = _post_norm(query_x + x_out, norm_alpha, norm_weight, norm_bias)
            out = torch.where(received, normed, query_x)
        return out
##For node -> token attention (variable nodes per token), on the blocked hit states
class AttentionLayer(nn.Module):
    def __init__(self, hidden_channels, num_heads=4, dropout=0.0, pre_norm=False, use_compile=True,
                 norm_type='layernorm', count_feature=False):
        super().__init__()
        assert hidden_channels % num_heads == 0
        self.hidden   = hidden_channels
        self.num_heads = num_heads
        self.head_dim  = hidden_channels // num_heads
        self.scale     = math.sqrt(self.head_dim)
        self.dropout   = dropout
        self.pre_norm  = pre_norm
        self.count_feature = count_feature   ##each head's logsumexp over the event's hits as an extra MLP input
        core = CompiledLayerCore(hidden_channels, num_heads, self.scale, dropout, pre_norm, count_feature)
        self.core = torch.compile(core) if use_compile else core
        self.q_proj = nn.Linear(hidden_channels, hidden_channels, bias=False)
        self.k_proj = nn.Linear(hidden_channels, hidden_channels, bias=False)
        self.v_proj = nn.Linear(hidden_channels, hidden_channels, bias=False)
        self.mlp_l1 = nn.Linear(2 * hidden_channels + (num_heads if count_feature else 0), hidden_channels)
        self.mlp_l2 = nn.Linear(hidden_channels, hidden_channels)
        if pre_norm:
            self.norm_q  = make_norm(norm_type, hidden_channels)
            self.norm_kv = make_norm(norm_type, hidden_channels)
        else:
            self.norm = make_norm(norm_type, hidden_channels)

    def forward(self, query_x, kv_x, valid, block_event, batch_size, num_special_tokens):
        # query_x: (batch_size * total_tokens, hidden), the (special and) latent tokens of each event;
        # kv_x: (blocks * block_size, hidden), the blocked hit states
        num_blocks = valid.size(0)

        if self.pre_norm:
            mlp_query = self.norm_q(query_x)
            kv_in     = self.norm_kv(kv_x)
            norm_alpha, norm_weight, norm_bias = None, None, None
        else:
            mlp_query = query_x
            kv_in     = kv_x
            norm_alpha, norm_weight, norm_bias = getattr(self.norm, 'alpha', None), self.norm.weight, self.norm.bias

        ##the latent tokens' queries; special tokens (none here) have no hits to attend
        Q = self.q_proj(mlp_query).view(batch_size, -1, self.num_heads, self.head_dim)[:, num_special_tokens:]
        K_hm = to_heads(self.k_proj(kv_in), num_blocks, self.num_heads, self.head_dim)
        V_hm = to_heads(self.v_proj(kv_in), num_blocks, self.num_heads, self.head_dim)

        out = self.core(
            Q, K_hm, V_hm, valid, block_event, batch_size, num_special_tokens, query_x, mlp_query,
            self.mlp_l1.weight, self.mlp_l1.bias,
            self.mlp_l2.weight, self.mlp_l2.bias,
            norm_alpha, norm_weight, norm_bias,
        )

        return out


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

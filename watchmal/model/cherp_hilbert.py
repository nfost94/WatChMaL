import math
import torch
import torch.nn as nn
import torch.nn.functional as F
'''
CheRPHilbert: window latents along a Hilbert curve, the curve changed from layer to layer, on the pooling and the blocked
layout of CheRPFourierPrePool (watchmal/model/cherp_fourier_prepool.py). No Fourier features: the raw (time, charge, x, y, z) of a hit go into the node encoder; pos_cols only
gives the positions for the curve.

Windows. In every layer the hits of an event are sorted along a 3D Hilbert curve through their normalised PMT positions and
laid out in blocks of block_size consecutive hits (the last block of an event padded with empty slots). A block is a window,
and the same blocks shifted by half a block are a second set, so each hit is in two windows. Each window has a latent token:
an event with n hits has ceil(n / block_size) windows of the first kind and one more of the second kind (the first and the
last half blocks), padded to the batch's largest count with a mask in the token blocks. Besides the window latents there are
num_tokens global latents that every hit of the event reads and writes. Windows have equal hit counts, so a window's footprint
on the detector measures the event's light. The latents start as rows of a frozen orthogonal basis: one row per global
latent, one for the first kind of window latent and one for the second kind.

n2t and t2n are per block. The block's hits talk to the block's three window latents (its own window and the two shifted ones
it overlaps) and to the global latents, and each hit to its own two windows and the globals only (a mask). n2t is regular
attention, not slot attention: each latent takes the softmax average of the values over its own hits (a window's, or the
event's for a global latent), so the latents do not compete for a hit; the softmax is done in pieces per block with a max per
latent (a scatter_reduce) and the pieces are added up per token row. t2n is the softmax of each hit over its own latents. The
attention cost of a hit is 2 + num_tokens scores whatever the window size (3 + num_tokens computed, one masked). Information
crosses the window boundaries through the shifted windows and through the token self-attention, which is over all the latents.

The curve changes between layers. Layer i orders the hits along the Hilbert curve of its own permutation of the position
axes, scaled into half of the box and offset (ORDER_VARIANTS, cycled), so that the curve's cell boundaries fall in different
places in each layer; each event's random rotation (RandomCylindricalTransform) changes the order again. The hit states are
gathered into the new order before each layer, one gather of the nodes. The blocks themselves (which slots are padding, which
block belongs to which event) do not depend on the order. Window j of one layer's curve is other hits than window j of the
next layer's, so the window latents start again from their frozen rows at every layer (what the windows learned has been
written to the hits by the t2n); the CLS, hint and global latents carry on from layer to layer.

As CheRPFourierSlot: before the first layer the encoded hits give three hint tokens (sum, mean and max pools, each with its own
projection) right after the CLS, num_pre_layers token blocks run over the CLS and hint tokens only, and after the last layer
the final hit nodes give three pooled tokens for the end layers. The tokens are ordered [CLS, 3 hint tokens, num_tokens
global latents, window latents of the first kind, window latents of the second kind, 3 pooled end tokens], and the CLS is
read out. pool_n_ref divides the sum pools only.

norm_type sets every norm (node encoder, n2t, t2n, token blocks, head): 'layernorm', or 'dyt', Dynamic Tanh (Zhu et al.
2025, Transformers without Normalization): gamma * tanh(alpha x) + beta per channel, alpha one learned scalar, which keeps a
hit's size where LayerNorm rescales every hit to the same size (as cherp_window_dyt.py).
'''
DYT_ALPHA_INIT = 0.5   # the paper's default (and OmniLearned's)
HILBERT_BITS = 10      # positions quantised to 2^10 per axis over the [0, 1] range of the scaled and offset positions

##the curve of layer i is ORDER_VARIANTS[i % len]: the axes of the normalised position taken in this order, then scaled by a half
##and offset by this much (0, 0.25 or 0.5) on each axis, so the data fill a different half of each axis of the curve's box
ORDER_VARIANTS = (((0, 1, 2), (0.25, 0.25, 0.25)),
                  ((1, 2, 0), (0.0, 0.5, 0.25)),
                  ((2, 0, 1), (0.5, 0.0, 0.0)),
                  ((0, 2, 1), (0.25, 0.0, 0.5)))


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


def hilbert_index_3d(q, bits):
    """Hilbert-curve index of integer points q (n, 3), each coordinate in [0, 2^bits), by Skilling's transform
    (Programming the Hilbert curve, AIP Conf. Proc. 707, 2004): neighbours along the curve are neighbours in 3D."""
    X = q.clone()
    M = 1 << (bits - 1)
    Q = M
    while Q > 1:                                  # inverse undo
        P = Q - 1
        for i in range(3):
            hi = (X[:, i] & Q) != 0
            X[:, 0] = torch.where(hi, X[:, 0] ^ P, X[:, 0])
            t = torch.where(hi, torch.zeros_like(X[:, 0]), (X[:, 0] ^ X[:, i]) & P)
            X[:, 0] = X[:, 0] ^ t
            X[:, i] = X[:, i] ^ t
        Q >>= 1
    for i in range(1, 3):                         # Gray encode
        X[:, i] = X[:, i] ^ X[:, i - 1]
    t = torch.zeros_like(X[:, 0])
    Q = M
    while Q > 1:
        t = torch.where((X[:, 2] & Q) != 0, t ^ (Q - 1), t)
        Q >>= 1
    X = X ^ t[:, None]
    h = torch.zeros_like(X[:, 0])
    for b in range(bits - 1, -1, -1):             # interleave the transposed bits into one index
        for i in range(3):
            h = (h << 1) | ((X[:, i] >> b) & 1)
    return h


def _hilbert_key(pos, batch):
    # event-major sort key: hits grouped by event, then along the curve within it
    q = (pos * (1 << HILBERT_BITS)).long().clamp(0, (1 << HILBERT_BITS) - 1)
    return batch.long() * (1 << (3 * HILBERT_BITS)) + hilbert_index_3d(q, HILBERT_BITS)


##Latent Transformer Block (t2t) for the latent tokens; can be shared across all layers or not. pad_mask (events, tokens), True on the
##padded window latents, keeps them out of the attention as keys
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

    def forward(self, x, pad_mask=None):
        if self.pre_norm:
            h = self.norm1(x)
            attn_out, _ = self.attn(h, h, h, key_padding_mask=pad_mask)
            x = x + attn_out
            return x + self.mlp(self.norm2(x))
        attn_out, _ = self.attn(x, x, x, key_padding_mask=pad_mask)
        x = self.norm1(x + attn_out)
        return self.norm2(x + self.mlp(x))


def block_layout(batch, num_events, block_size):
    """
    The blocked layout of a batch whose hits are sorted by event (PyG batches are): each event's hits are cut into blocks
    of block_size consecutive hits and the last block of an event is padded with empty slots.
    Returns slot (N,), the row of the (blocks * block_size) layout that the j-th hit of an event goes to, j counted in the
    order the hits are laid out in (any order within the event); block_event (blocks,), the event of each block;
    block_j (blocks,), the index of each block within its event; n_blocks (events,); max_blocks, the largest of them (an int);
    valid (blocks, block_size), False on the padded slots.
    """
    counts      = torch.bincount(batch, minlength=num_events)
    n_blocks    = (counts + block_size - 1) // block_size
    block_start = torch.cumsum(n_blocks, 0) - n_blocks
    hit_start   = torch.cumsum(counts, 0) - counts
    slot        = block_start[batch] * block_size + torch.arange(batch.numel(), device=batch.device) - hit_start[batch]
    num_blocks, max_blocks = torch.stack([n_blocks.sum(), n_blocks.max()]).tolist()   ##the one host sync of the layout
    block_event = torch.repeat_interleave(torch.arange(num_events, device=batch.device), n_blocks, output_size=num_blocks)
    block_j     = torch.arange(num_blocks, device=batch.device) - block_start[block_event]
    valid       = torch.zeros(num_blocks * block_size, dtype=torch.bool, device=batch.device)
    valid[slot] = True
    return slot, block_event, block_j, n_blocks, max_blocks, valid.view(num_blocks, block_size)


def latent_rows(block_event, block_j, num_global, num_special, max_blocks, total_tokens):
    """
    The token rows (of the batch's flattened (events * total_tokens) tokens) that each block talks to, (blocks, num_global + 3):
    the global latents of its event, its own window, and the two shifted windows that overlap it (its first half belongs to the
    shifted window of the same index, its second half to the next one).
    """
    base = block_event * total_tokens + num_special
    glob = base[:, None] + torch.arange(num_global, device=base.device)
    own  = base + num_global + block_j
    sh0  = base + num_global + max_blocks + block_j
    return torch.cat([glob, own[:, None], sh0[:, None], sh0[:, None] + 1], dim=1)


def token_valid(n_blocks, num_special, num_global, max_blocks):
    """(events, tokens) bool, False on the padded window latents (an event with n_blocks blocks has n_blocks windows of the first
    kind and n_blocks + 1 of the second)"""
    valid = torch.ones(n_blocks.numel(), num_special + num_global + 2 * max_blocks + 1, dtype=torch.bool, device=n_blocks.device)
    start = num_special + num_global
    valid[:, start:start + max_blocks] = torch.arange(max_blocks, device=n_blocks.device)[None] < n_blocks[:, None]
    valid[:, start + max_blocks:] = torch.arange(max_blocks + 1, device=n_blocks.device)[None] <= n_blocks[:, None]
    return valid


def to_heads(x, num_blocks, num_heads, head_dim):
    """(blocks * block_size, hidden) -> (blocks, heads, block_size, head_dim), contiguous: the layout of the batched matmuls"""
    return x.view(num_blocks, -1, num_heads, head_dim).permute(0, 2, 1, 3).contiguous()


# Dense token -> node core (t2n), per block: every hit attends its own two window latents and the global latents
class DenseTokenLayerCore(nn.Module):
    def __init__(self, hidden_channels, num_heads, scale, dropout, pre_norm=False):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = hidden_channels // num_heads
        self.scale = scale
        self.dropout = dropout
        self.pre_norm = pre_norm

    def forward(self, Q_hm, K, V, lat_index, member_t, valid, query_x, mlp_query,
                mlp_weight1, mlp_bias1, mlp_weight2, mlp_bias2,
                norm_alpha, norm_weight, norm_bias):
        # Q_hm: (blocks, heads, block_size, head_dim); K, V: (token rows, heads, head_dim); lat_index: (blocks, L), the token
        # rows of each block's latents; member_t: (block_size, L), True where a hit belongs to a latent
        K_b = K[lat_index].permute(0, 2, 3, 1)   # (blocks, heads, head_dim, L)
        V_b = V[lat_index].permute(0, 2, 1, 3)   # (blocks, heads, L, head_dim)

        scores = torch.matmul(Q_hm, K_b) / self.scale                              # (blocks, heads, block_size, L)
        attn_weights = F.softmax(scores.masked_fill(~member_t, float('-inf')), dim=-1)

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

## For dense latent token -> node attention, on the blocked hit states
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

    def forward(self, query_x, kv_tokens, valid, lat_index, member_t):
        # query_x: (blocks * block_size, hidden) the blocked hit states; kv_tokens: (events * tokens, hidden), every token row
        num_blocks = valid.size(0)

        if self.pre_norm:
            mlp_query = self.norm_q(query_x)
            kv_in     = self.norm_kv(kv_tokens)
            norm_alpha, norm_weight, norm_bias = None, None, None
        else:
            mlp_query = query_x
            kv_in     = kv_tokens
            norm_alpha, norm_weight, norm_bias = getattr(self.norm, 'alpha', None), self.norm.weight, self.norm.bias

        Q_hm = to_heads(self.q_proj(mlp_query), num_blocks, self.num_heads, self.head_dim)
        K = self.k_proj(kv_in).view(-1, self.num_heads, self.head_dim)
        V = self.v_proj(kv_in).view(-1, self.num_heads, self.head_dim)

        out = self.core(
            Q_hm, K, V, lat_index, member_t, valid, query_x, mlp_query,
            self.mlp_l1.weight, self.mlp_l1.bias,
            self.mlp_l2.weight, self.mlp_l2.bias,
            norm_alpha, norm_weight, norm_bias,
        )

        return out

# Node -> token core (n2t), per block, regular attention: a latent takes the softmax average of the values over its own hits, in
# pieces per block that are added up per token row
class CompiledLayerCore(nn.Module):
    def __init__(self, hidden_channels, num_heads, scale, dropout, pre_norm=False):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = hidden_channels // num_heads
        self.scale = scale
        self.dropout = dropout
        self.pre_norm = pre_norm

    def forward(self, Q, K_hm, V_hm, valid, lat_index, member, query_x, mlp_query,
                mlp_weight1, mlp_bias1, mlp_weight2, mlp_bias2,
                norm_alpha, norm_weight, norm_bias):
        # Q: (token rows, heads, head_dim); K_hm, V_hm: (blocks, heads, block_size, head_dim); lat_index: (blocks, L), the token
        # rows of each block's latents; member: (L, block_size), True where a hit belongs to a latent
        Q_b = Q[lat_index].permute(0, 2, 1, 3)                                      # (blocks, heads, L, head_dim)
        scores = (torch.matmul(Q_b, K_hm.transpose(-1, -2)) / self.scale).float()   # (blocks, heads, L, block_size)

        ##regular attention: a latent takes the softmax average of the values over its own hits (a window's, or the event's for a
        ##global latent), so the latents do not compete for a hit. The softmax is done in pieces per block: a latent's max over
        ##its hits across the blocks is only a stabilising shift, so no gradient goes through it. Only a latent's own hits
        ##(member) that are real (valid) count; a latent without any gets a shift of 0 and weights of 0
        rows = lat_index.reshape(-1)
        scores = scores.masked_fill(~(member[None, None] & valid[:, None, None, :]), float('-inf'))
        block_max = scores.detach().amax(dim=-1)                                    # (blocks, heads, L)
        token_max = block_max.new_full((query_x.size(0), self.num_heads), float('-inf')).scatter_reduce(
            0, rows[:, None].expand(-1, self.num_heads), block_max.permute(0, 2, 1).reshape(-1, self.num_heads), 'amax')
        token_max = torch.where(torch.isinf(token_max), torch.zeros_like(token_max), token_max)
        weights   = torch.exp(scores - token_max[lat_index].permute(0, 2, 1).unsqueeze(-1))   # 0 on other latents' hits and padded slots
        block_sum = weights.sum(dim=-1)                                             # (blocks, heads, L)

        if self.training and self.dropout > 0:
            weights = F.dropout(weights, p=self.dropout)   ##after the sums, so it acts on the normalised weights below

        block_acc = torch.matmul(weights.to(V_hm.dtype), V_hm).float()              # (blocks, heads, L, head_dim)
        ##the pieces of every block added into the token rows they belong to (a global latent gets one from every block of its
        ##event, a shifted window from two)
        token_acc = block_acc.new_zeros((query_x.size(0), self.num_heads, self.head_dim)).index_add(
            0, rows, block_acc.permute(0, 2, 1, 3).reshape(-1, self.num_heads, self.head_dim))
        token_sum = block_sum.new_zeros((query_x.size(0), self.num_heads)).index_add(
            0, rows, block_sum.permute(0, 2, 1).reshape(-1, self.num_heads))
        ##a latent's softmax average: the weighted values over the sum of its weights; a latent without hits (a padded window, the
        ##CLS and the hint tokens) keeps 0
        agg = (token_acc / token_sum.clamp_min(1e-30).unsqueeze(-1)).to(query_x.dtype).reshape(query_x.size(0), -1)

        received = agg.abs().sum(dim=-1, keepdim=True) > 0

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

##For node -> token attention, on the blocked hit states
class AttentionLayer(nn.Module):
    def __init__(self, hidden_channels, num_heads=4, dropout=0.0, pre_norm=False, use_compile=True,
                 norm_type='layernorm'):
        super().__init__()
        assert hidden_channels % num_heads == 0
        self.hidden   = hidden_channels
        self.num_heads = num_heads
        self.head_dim  = hidden_channels // num_heads
        self.scale     = math.sqrt(self.head_dim)
        self.dropout   = dropout
        self.pre_norm  = pre_norm
        core = CompiledLayerCore(hidden_channels, num_heads, self.scale, dropout, pre_norm)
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

    def forward(self, query_x, kv_x, valid, lat_index, member):
        # query_x: (events * tokens, hidden), every token row; kv_x: (blocks * block_size, hidden), the blocked hit states
        num_blocks = valid.size(0)

        if self.pre_norm:
            mlp_query = self.norm_q(query_x)
            kv_in     = self.norm_kv(kv_x)
            norm_alpha, norm_weight, norm_bias = None, None, None
        else:
            mlp_query = query_x
            kv_in     = kv_x
            norm_alpha, norm_weight, norm_bias = getattr(self.norm, 'alpha', None), self.norm.weight, self.norm.bias

        Q = self.q_proj(mlp_query).view(-1, self.num_heads, self.head_dim)
        K_hm = to_heads(self.k_proj(kv_in), num_blocks, self.num_heads, self.head_dim)
        V_hm = to_heads(self.v_proj(kv_in), num_blocks, self.num_heads, self.head_dim)

        out = self.core(
            Q, K_hm, V_hm, valid, lat_index, member, query_x, mlp_query,
            self.mlp_l1.weight, self.mlp_l1.bias,
            self.mlp_l2.weight, self.mlp_l2.bias,
            norm_alpha, norm_weight, norm_bias,
        )

        return out

# Sum, mean and max pools of the blocked hit nodes per event, over the real slots only, stacked as (events, 3, hidden) in that
# order. The sum is scaled by 1 / n_ref and keeps the event's size; the mean is the sum over the event's hit count; the max
# is the largest value of each channel. An event without hits gives zeros for all three. Accumulated in float32 (a sum over
# thousands of hits would lose precision in bf16) and returned in the nodes' dtype; no parameters, so it compiles like the
# n2t core. The order of the hits in the blocks does not matter to it
class CompiledPoolCore(nn.Module):
    def __init__(self, n_ref):
        super().__init__()
        self.n_ref = n_ref

    def forward(self, nodes, valid, block_event, batch_size):
        blocks = nodes.view(valid.size(0), valid.size(1), -1).float()
        mask = valid.unsqueeze(-1)
        summed = torch.zeros((batch_size, nodes.size(-1)), device=nodes.device, dtype=torch.float32)
        summed.index_add_(0, block_event, torch.where(mask, blocks, 0.0).sum(dim=1))
        count = torch.zeros((batch_size, 1), device=nodes.device, dtype=torch.float32)
        count.index_add_(0, block_event, valid.sum(dim=1, keepdim=True).float())
        block_max = torch.where(mask, blocks, float('-inf')).amax(dim=1)
        maxed = torch.full((batch_size, nodes.size(-1)), float('-inf'), device=nodes.device, dtype=torch.float32)
        maxed = maxed.scatter_reduce(0, block_event[:, None].expand_as(block_max), block_max, 'amax')
        maxed = torch.where(count > 0, maxed, 0.0)
        pooled = torch.stack([summed / self.n_ref, summed / count.clamp_min(1.0), maxed], dim=1)
        return pooled.to(nodes.dtype)


# One Linear(hidden, hidden) per pool (sum, mean, max), each applied to its own pool: (events, 3, hidden) -> (events, 3,
# hidden), the three tokens. Initialised as nn.Linear is
class PoolTokenProj(nn.Module):
    def __init__(self, hidden_channels, num_pools=3):
        super().__init__()
        bound = 1.0 / math.sqrt(hidden_channels)
        self.weight = nn.Parameter(torch.empty(num_pools, hidden_channels, hidden_channels).uniform_(-bound, bound))
        self.bias = nn.Parameter(torch.empty(num_pools, hidden_channels).uniform_(-bound, bound))

    def forward(self, pooled):
        return torch.einsum('ekh,khc->ekc', pooled, self.weight) + self.bias


class CheRPHilbert(nn.Module):
    def __init__(
        self,
        in_channels,
        hidden_channels,
        out_channels,
        pos_cols=(2, 3, 4), ##columns of data.x holding the normalised x, y, z (in [0, 1]): the positions the Hilbert curves go through
        pool_n_ref=500, ##typical number of hits in an event (set it from the training median): the summed final nodes are
                        ##divided by this constant before the projection, so that the pooled token starts O(1)
        block_size=64, ##hits per window (and per block of the blocked layout): the padding is below block_size slots per event
                       ##(about 1% of the slots at 64 for ~3000-hit events); even, since the shifted windows are offset by half
        num_layers=4,
        num_heads=4,
        num_tokens=2, ##global latents, which every hit of the event reads and writes (the window latents come on top)
        num_end_layers=2,
        num_pre_layers=2, ##token transformer blocks before the first n2t, over the CLS and hint tokens only (no hits yet)
        token_layers_per_step=1,
        use_nhits=False,
        use_event_total_charge=False,
        dropout=0.0, ##dropout on attention and MLP layers
        node_dropout=0.0, ##drop out on node features before token attention; regularization and robustness
        pre_norm=False, ##For shallow networks, pre_norm is not needed and can underfit; for deeper networks, pre_norm is recommended to avoid gradient issues/stability
        norm_type='layernorm', ##every norm: 'layernorm' or 'dyt' (Dynamic Tanh, which keeps each hit's size)
        shared_token_transformer=True, ##T2T latent trasnformer is shared across all layers (weight-tied) or not (one per layer)
        use_compile=True, ##torch.compile reduces VRAM usage and should retain speed, (feedback welcome)
        log_stats=False, ##diagnostic only: collect self.head's ReLU activation stats (frac_dead, mean)
                         ##into self._head_act_stats each forward call. Plain instance attribute, not a
                         ##buffer/parameter -- state_dict() and checkpoint transferability are unaffected
                         ##whether this is on or off.
        global_feature_noise=0.0, ##training-only relative gaussian noise (std) on the n_hits / event_total_charge
                                  ##global inputs, so they can't act as an exact per-event lookup key. Like
                                  ##node_dropout it is gated on self.training and adds no parameters/buffers,
                                  ##so state_dict() and checkpoint transferability are unaffected.
    ):
        super().__init__()
        assert block_size % 2 == 0, 'the shifted windows are offset by half a block'
        self.log_stats = log_stats

        self.hidden_channels       = hidden_channels
        self.num_heads             = num_heads
        self.num_tokens            = num_tokens
        self.num_layers            = num_layers
        self.use_nhits             = use_nhits
        self.use_event_total_charge = use_event_total_charge
        self.use_global_token      = use_nhits or use_event_total_charge
        self.num_hint_tokens       = 3   # the sum, mean and max pools of the encoded hits, right after the CLS
        self.num_special_tokens    = 1 + self.num_hint_tokens   # the CLS and the hint tokens: not queries of the n2t, not keys of the t2n
        self.node_dropout          = node_dropout
        self.block_size            = block_size
        self.global_feature_noise  = global_feature_noise
        self.pre_norm              = pre_norm
        self.shared_token_transformer = shared_token_transformer

        if isinstance(token_layers_per_step, int):
            self.token_layers_per_step = [token_layers_per_step] * num_layers
        else:
            assert len(token_layers_per_step) == num_layers
            self.token_layers_per_step = list(token_layers_per_step)

        ##frozen orthogonal basis, never trained: one row per global latent, then one for the window latents of the first kind
        ##and one for those of the second kind
        token_init = torch.empty(num_tokens + 2, hidden_channels)
        nn.init.orthogonal_(token_init)
        self.register_buffer('token_embed', token_init)

        ##which of a block's latents each of its hits belongs to, (num_tokens + 3, block_size): the globals and the block's own
        ##window for every hit, the shifted window of the same index for the first half, the next one for the second half
        member = torch.ones(num_tokens + 3, block_size, dtype=torch.bool)
        member[num_tokens + 1, block_size // 2:] = False
        member[num_tokens + 2, :block_size // 2] = False
        self.register_buffer('member', member, persistent=False)
        self.register_buffer('member_t', member.t().contiguous(), persistent=False)

        self.pos_cols = list(pos_cols)
        self.register_buffer('order_offsets', torch.tensor([offset for _, offset in ORDER_VARIANTS]), persistent=False)
        self.hilbert_key = torch.compile(_hilbert_key, dynamic=True) if use_compile else _hilbert_key

        self.cls_token = nn.Parameter(torch.zeros(1, hidden_channels))
        nn.init.normal_(self.cls_token, std=0.02)
        ## initialise cls token with scale features (nhits, total_charge) if enabled; else zero vector
        if self.use_global_token:
            global_dim = int(use_nhits) + int(use_event_total_charge)
            self.global_token_proj = nn.Linear(global_dim, hidden_channels) ##single learned projection

        ## node encoder for the PMT features: NodeEncoder's Linear -> GELU -> norm -> Linear, with the model's norm
        self.encoder = nn.Sequential(
                nn.Linear(in_channels, hidden_channels),
                nn.GELU(),
                make_norm(norm_type, hidden_channels),
                nn.Linear(hidden_channels, hidden_channels))
        ## Final regression/classifcation head
        self.head = nn.Sequential(
                make_norm(norm_type, hidden_channels),
                nn.Linear(hidden_channels, hidden_channels),
                nn.ReLU(),
                nn.Linear(hidden_channels, out_channels, bias=True))
        ##Node to token operation: each latent takes the softmax average of the values over its own hits
        self.n2t_layers = nn.ModuleList([
            AttentionLayer(hidden_channels, num_heads, dropout, pre_norm=pre_norm,
                           use_compile=use_compile, norm_type=norm_type)
            for _ in range(num_layers)
        ])
        ##Dense token to node operation
        self.t2n_layers = nn.ModuleList([
            DenseTokenAttentionLayer(hidden_channels, num_heads, dropout, pre_norm=pre_norm, use_compile=use_compile,
                                     norm_type=norm_type)
            for _ in range(num_layers - 1)
        ])

        # shared: one weight-tied transformer reused every invocation; else one per invocation
        if shared_token_transformer:
            self.token_transformer = TokenTransformerBlock(hidden_channels, num_heads, dropout, pre_norm=pre_norm,
                                                           norm_type=norm_type)
        else:
            total_token_layers = sum(self.token_layers_per_step)
            self.token_transformers = nn.ModuleList([
                TokenTransformerBlock(hidden_channels, num_heads, dropout, pre_norm=pre_norm, norm_type=norm_type)
                for _ in range(total_token_layers)
            ])
        ## Final transformer layers for refinement of the CLS readout
        self.transformerend_layers = nn.ModuleList([
            TokenTransformerBlock(hidden_channels, num_heads, dropout, pre_norm=pre_norm, norm_type=norm_type)
            for _ in range(num_end_layers)
        ])
        ## Sum, mean and max pools of the hit nodes, one core for both uses, each pool with its own projection to a token: the
        ## final nodes give three more tokens for the end layers, the encoded nodes give the three hint tokens
        pool_core = CompiledPoolCore(pool_n_ref)
        self.pool_core = torch.compile(pool_core) if use_compile else pool_core
        self.pool_proj = PoolTokenProj(hidden_channels)
        self.pre_pool_proj = PoolTokenProj(hidden_channels)
        ## Token transformer blocks before the first n2t: the CLS and hint tokens only (not the latents), no hits yet; their
        ## own weights, not the shared block's
        self.pre_token_transformers = nn.ModuleList([
            TokenTransformerBlock(hidden_channels, num_heads, dropout, pre_norm=pre_norm, norm_type=norm_type)
            for _ in range(num_pre_layers)
        ])

    ##combine tokens (CLS + hint + global latents + window latents) with optional global features (nhits, tot_charge) for input to
    ##the token transformer: (events * tokens, hidden)
    def get_tokens(self, data, batch, hints, batch_size, max_blocks):
        glob  = self.token_embed[:self.num_tokens].unsqueeze(0).expand(batch_size, -1, -1)
        win_a = self.token_embed[self.num_tokens].expand(batch_size, max_blocks, -1)
        win_b = self.token_embed[self.num_tokens + 1].expand(batch_size, max_blocks + 1, -1)

        cls = self.cls_token.unsqueeze(0).expand(batch_size, -1, -1)

        if self.use_global_token:
            feats = []
            if self.use_nhits:
                feats.append(data.n_hits.unsqueeze(1))
            if self.use_event_total_charge:
                feats.append(data.event_total_charge.unsqueeze(1))
            global_input = torch.cat(feats, dim=1).to(batch.device).float()
            if self.training and self.global_feature_noise > 0.0:
                global_input = global_input * (1.0 + self.global_feature_noise * torch.randn_like(global_input))
            cls = cls + self.global_token_proj(global_input).unsqueeze(1)

        all_tokens = torch.cat([cls, hints, glob, win_a, win_b], dim=1)   # CLS (hint-initialised, if enabled) at slot 0, then the hint tokens
        return all_tokens.reshape(-1, all_tokens.size(-1))

    def forward(self, data):
        x, batch   = data.x, data.batch
        num_nodes  = x.size(0)
        batch_size = data.num_graphs
        ## Encode nodes from the data inputs
        nodes = self.encoder(x)
        ##Optional dropout on nodes (for regularization and robustness)
        if self.training and self.node_dropout > 0.0:
            mask = torch.bernoulli(
                torch.full((num_nodes, 1), 1.0 - self.node_dropout, device=nodes.device)
            )
            nodes = nodes * mask
        ##Blocked layout, built once and shared by every layer: each event's hits in blocks of block_size, the last block of
        ##an event padded with empty slots. Which slots are padding and which event a block belongs to do not depend on the
        ##order of the hits, so a layer's order only changes which hit goes to which slot
        slot, block_event, block_j, n_blocks, max_blocks, valid = block_layout(batch, batch_size, self.block_size)
        num_slots = valid.numel()
        ##the slot of every hit in each layer's order: its sorted position along that layer's Hilbert curve (hits grouped by
        ##event, then along the curve) is the j-th hit of its event
        pos = x[:, self.pos_cols]
        node_ids = torch.arange(num_nodes, device=x.device)
        layer_slots = []
        for i in range(self.num_layers):
            perm, _ = ORDER_VARIANTS[i % len(ORDER_VARIANTS)]
            pos_i = 0.5 * pos[:, list(perm)] + self.order_offsets[i % len(ORDER_VARIANTS)].to(pos.dtype)
            order = torch.sort(self.hilbert_key(pos_i, batch), stable=True).indices
            rank = torch.empty_like(order)
            rank[order] = node_ids
            layer_slots.append(slot[rank])
        nodes = nodes.new_zeros((num_slots, self.hidden_channels)).index_copy(0, layer_slots[0], nodes)
        ##Hint tokens: the sum, mean and max pools of the encoded hits (before any layer), each projected to a token and placed
        ##right after the CLS
        hints = self.pre_pool_proj(self.pool_core(nodes, valid, block_event, batch_size))
        tokens = self.get_tokens(data, batch, hints, batch_size, max_blocks)
        total_tokens = self.num_special_tokens + self.num_tokens + 2 * max_blocks + 1
        ##the token rows each block talks to, and the window latents that are padding (the event has fewer blocks than the largest)
        lat_index = latent_rows(block_event, block_j, self.num_tokens, self.num_special_tokens, max_blocks, total_tokens)
        pad_mask = ~token_valid(n_blocks, self.num_special_tokens, self.num_tokens, max_blocks)
        ##Pre-layers: token transformer blocks over the CLS and the hint tokens only before the first n2t; the latents stay
        ##as they are
        tokens_seq = tokens.view(batch_size, total_tokens, -1)
        specials = tokens_seq[:, :self.num_special_tokens]
        for layer in self.pre_token_transformers:
            specials = layer(specials)
        fixed = self.num_special_tokens + self.num_tokens   ##the CLS, hint and global latents: the same tokens in every batch
        window_init = tokens_seq[:, fixed:]
        tokens = torch.cat([specials, tokens_seq[:, self.num_special_tokens:]], dim=1).reshape(-1, self.hidden_channels)
        token_layer_idx = 0 ##Handles the case where each layer has multiple token transformer invocations (weight-tied or not)
        for i in range(self.num_layers):
            if i > 0:
                ##gather the hit states into this layer's order: the hit in slot layer_slots[i-1][h] moves to layer_slots[i][h]
                ##(the padded slots are the same in every order and stay where they are)
                src = torch.arange(num_slots, device=nodes.device)
                src[layer_slots[i]] = layer_slots[i - 1]
                nodes = nodes[src]
                ##the window latents start again from their frozen rows: window j of one layer's curve is other hits than window j
                ##of the next layer's, so the state it left would be a summary of hits it no longer reads. The CLS, hint and global
                ##latents carry on, and the hits carry what the windows wrote to them
                tokens = torch.cat([tokens.view(batch_size, total_tokens, -1)[:, :fixed], window_init],
                                   dim=1).reshape(-1, self.hidden_channels)
            ##n2t pass: each latent takes the weighted mean of the hits that gave it weight (CLS and hint tokens untouched)
            tokens = self.n2t_layers[i](tokens, nodes, valid, lat_index, self.member)
            ##Grab the tokens
            tokens_seq = tokens.view(batch_size, total_tokens, -1)
            ##Handle t2t passes (weight-tied or not) -- CLS token is included in the t2t passes
            for _ in range(self.token_layers_per_step[i]):
                if self.shared_token_transformer:
                    tokens_seq = self.token_transformer(tokens_seq, pad_mask)
                else:
                    tokens_seq = self.token_transformers[token_layer_idx](tokens_seq, pad_mask)
                    token_layer_idx += 1
            tokens = tokens_seq.reshape(-1, self.hidden_channels)

            if i < self.num_layers - 1: ##skip t2n on the last layer, since the CLS token is used for the final readout
                # every hit reads its own two window latents and the global latents (a hit never gathers a padded window)
                nodes = self.t2n_layers[i](nodes, tokens, valid, lat_index, self.member_t)

        token_out = tokens.view(batch_size, total_tokens, -1)

        # Diagnostic only -- plain instance attributes, not buffers/parameters, so they
        # never touch state_dict() and a checkpoint trained with this present loads
        # identically to one without it. Pulled by the engine for wandb logging when
        # present (hasattr-gated there); the base model's weights are unaffected either
        # way, and forward() behaves the same whether or not anything reads these after.
        # Over the CLS, the hint tokens and the global latents only: the window latents vary in number from batch to batch.
        with torch.no_grad():
            token_norm = F.normalize(token_out[:, :fixed], p=2, dim=-1)
            sim = torch.bmm(token_norm, token_norm.transpose(1, 2)).mean(dim=0)
            sim.fill_diagonal_(0)
            self.token_sim        = sim.sum(dim=-1) / (fixed - 1)
            self.token_sim_matrix = sim

        ##sum, mean and max pools of the final hit nodes (after the last t2n), real slots only, as three more tokens for the
        ##end layers; accumulated in float32 inside the compiled pool core, which hands back the nodes' dtype for the
        ##projections. The sum is not divided by the event's hit count, so it carries the event's size. The CLS stays at slot 0
        pool_tokens = self.pool_proj(self.pool_core(nodes, valid, block_event, batch_size))
        token_out = torch.cat([token_out, pool_tokens], dim=1)
        end_mask = torch.cat([pad_mask, pad_mask.new_zeros(batch_size, pool_tokens.size(1))], dim=1)

        for layer in self.transformerend_layers:
            token_out = layer(token_out, end_mask)

        cls_out = token_out[:, 0, :]   # CLS token at slot 0
        ##MLP head for regression/classification on CLS token
        if not self.log_stats:
            output = self.head(cls_out)
        else:
            output = cls_out
            head_act_stats = {}
            for name, layer in self.head.named_children():
                output = layer(output)
                if isinstance(layer, (nn.ReLU, nn.GELU)):
                    head_act_stats[f'head_{name}'] = {
                        'frac_dead': (output.abs() < 1e-6).float().mean().item(),
                        'mean': output.abs().mean().item(),
                    }
            self._head_act_stats = head_act_stats

        return output

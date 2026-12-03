import math
import torch
import torch.nn as nn
import torch.nn.functional as F
'''
CheRPFourierSlot: CheRPFourierPrePool (watchmal/model/cherp_fourier_prepool.py) with slot-attention competition in the n2t
(Locatello et al. 2020). Each hit splits its weight over its event's tokens, a softmax over the tokens per head, and a
token's vector is the mean of the hits' values weighted by the weight it received. The hits are divided among the tokens, so
no token can ignore a hit that every other token also ignores: noise hits have to go somewhere (a latent has to learn to take
them as a dump slot). The sum of a token's weights, its soft hit count, is divided out, as CheRPFourierPrePool's softmax
divides out its sum. Every block holds all of its event's tokens, so the softmax needs no event-level max and no
scatter_reduce; the per-token sums are added up over the blocks as before. The parameters and their names are those of
CheRPFourierPrePool; the function is different.

CheRPFourierPrePool: CheRPFourierBlocked (watchmal/model/cherp_fourier_blocked.py) with three pools of the hits instead of
one, used twice. A pool core takes, per event and over the real slots, the sum (divided by the constant pool_n_ref, so it
keeps the event's size), the mean (the sum over the event's hit count) and the max of each channel of the hit vectors, in
float32, and each pool goes through its own Linear to a token. Before the first layer the encoded hits give three hint
tokens, placed right after the CLS. They are special tokens like the CLS: the hits' n2t does not update them and the t2n
does not read them, only the token transformers do. num_pre_layers token transformer blocks (with their own weights) then
run over the CLS and the hint tokens only, before the first n2t. The latents are left out of them, so their layer-0 queries
are still the same frozen orthogonal basis in every event, and the event reaches them through the first token transformer
after the first n2t.
After the last t2n the final hit nodes give three more tokens, appended for the end layers where CheRPFourierBlocked appends
its single sum token. The CLS stays at slot 0, and the tokens are ordered [CLS, 3 hint tokens, latents, 3 end tokens]. A
CheRPFourierBlocked checkpoint does not load into it (the end projection changes shape).

CheRPFourierBlocked is CheRPFourierSoftScale (watchmal/model/cherp_fourier_softscale.py) with the hits in a blocked layout
instead of edge lists, so the n2t and t2n steps are batched matmuls and softmax pieces in native torch (no gather and
scatter over the nodes x tokens edges, no custom kernels), which keeps the model exportable. Its parameters and their names
are those of CheRPFourierSoftScale, and the two give the same outputs.

Blocked layout: after the encoder each event's hits are cut into blocks of block_size consecutive hits and the last block
of an event is padded with empty slots (fewer than block_size per event, about 1% of the slots at 64 for events of ~3000
hits), so the hit states are a (blocks * block_size, hidden) tensor kept in this layout through the whole network. The padded
slots are never updated, get weight 0 in the n2t and are masked out of the pool. n2t (slot attention here): per block one
batched matmul gives the scores of the event's tokens against its hits, the softmax over the tokens is done inside the block,
and the per-token sums of the weights and of the weighted values are added up per event with a small scatter over blocks. t2n: per block one batched matmul against
the event's token keys and values and a plain softmax over the tokens. The attention is still over the whole event, the blocks
only split the arithmetic. The softmax pieces are accumulated in float32.

Everything else is as CheRPFourierSoftScale: the n2t divides out each token's total weight, and the pools are where the
scale that this throws away comes back. It keeps the Fourier features of the hit time as well as of the position.

Each hit's min-max normalised time t gets sin/cos(2^k pi t) for k < time_fourier_bands, appended to the node-encoder
input next to the raw time, which stays as the unwrapped, unambiguous handle on absolute time. With the default
time span of 1350 ns per unit (Normalize feat_norm 550 to 1900 ns), 11 bands go from a 2700 ns wavelength down to
about 2.6 ns. Under VertexTimeShift a global shift rotates each pair by omega_k * delta, so the fine bands' absolute
phase is only meaningful once the model has found the event's time reference (the vt target supervises that).

In each n2t layer, every head of it, a hit weights each of its event's tokens by softmax over the tokens of
q . k / sqrt(head_dim), and a token averages the hits' values by the weight it received. A token's weights are divided by
their sum, so it says nothing of how much matched. The pools bring it back: the sum is not normalised by the event, so it carries the event's size, mostly the hit
count (with layernorm the encoder's norm rescales each hit's vector, so the charge enters through its direction; dyt keeps
the size); pool_n_ref only keeps the magnitude O(1) for a typical event. t2n and the token self-attention are softmax, as
before.

norm_type sets every norm (node encoder, n2t, t2n, token blocks, head): 'layernorm', as CheRPFourier, or 'dyt',
Dynamic Tanh (Zhu et al. 2025, Transformers without Normalization): gamma * tanh(alpha x) + beta per channel, alpha
one learned scalar, which keeps a hit's size where LayerNorm rescales every hit to the same size (as
cherp_window_dyt.py).

Otherwise as CheRPFourier: each hit's features (time, charge, x, y, z) followed by sin/cos(2^k pi x) of its
min-max normalised position for k < pos_fourier_bands.
'''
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
    def __init__(self, hidden_channels, num_heads, scale, dropout, pre_norm=False):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = hidden_channels // num_heads
        self.scale = scale
        self.dropout = dropout
        self.pre_norm = pre_norm

    def forward(self, Q, K_hm, V_hm, valid, block_event, num_events, num_special_tokens, query_x, mlp_query,
                mlp_weight1, mlp_bias1, mlp_weight2, mlp_bias2,
                norm_alpha, norm_weight, norm_bias):
        # Q: (num_events, latent tokens, heads, head_dim), the CLS excluded; K_hm, V_hm: (blocks, heads, block_size, head_dim)
        Q_b = Q[block_event].permute(0, 2, 1, 3)                                    # (blocks, heads, tokens, head_dim)
        scores = (torch.matmul(Q_b, K_hm.transpose(-1, -2)) / self.scale).float()   # (blocks, heads, tokens, block_size)

        ##slot attention (Locatello et al. 2020): each hit splits its weight over its event's tokens, a softmax over the tokens.
        ##Every block holds all of its event's tokens, so there is no event-level max or shift. The padded slots get weight 0
        ##(the mask is applied after the softmax, so their scores never need -inf)
        weights   = torch.softmax(scores, dim=2) * valid[:, None, None, :]          # (blocks, heads, tokens, block_size)
        block_sum = weights.sum(dim=-1)                                             # (blocks, heads, tokens)

        if self.training and self.dropout > 0:
            weights = F.dropout(weights, p=self.dropout)   ##after the sums, so it acts on the normalised weights below

        block_acc = torch.matmul(weights.to(V_hm.dtype), V_hm).float()              # (blocks, heads, tokens, head_dim)
        event_sum = block_sum.new_zeros((num_events,) + block_sum.shape[1:]).index_add(0, block_event, block_sum)
        event_acc = block_acc.new_zeros((num_events,) + block_acc.shape[1:]).index_add(0, block_event, block_acc)
        ##a token's mean is over the weight it received from its event's hits (event_sum, its soft hit count); the eps is slot
        ##attention's, and keeps a token that received almost nothing, or an event without hits, at ~0
        token_agg = (event_acc / (event_sum.unsqueeze(-1) + 1e-8)).to(query_x.dtype)   # (events, heads, tokens, head_dim)
        token_agg = token_agg.permute(0, 2, 1, 3).reshape(num_events, -1, self.num_heads * self.head_dim)
        ##the CLS (and any special token) has no hits
        agg = torch.cat([token_agg.new_zeros((num_events, num_special_tokens, token_agg.size(-1))), token_agg], dim=1)
        agg = agg.reshape(query_x.size(0), -1)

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
##For node -> token attention (variable nodes per token), on the blocked hit states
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

    def forward(self, query_x, kv_x, valid, block_event, batch_size, num_special_tokens):
        # query_x: (batch_size * total_tokens, hidden), the CLS and latent tokens of each event;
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

        ##the latent tokens' queries; the CLS has no hits to attend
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

# Sum, mean and max pools of the blocked hit nodes per event, over the real slots only, stacked as (events, 3, hidden) in that
# order. The sum is scaled by 1 / n_ref and keeps the event's size; the mean is the sum over the event's hit count; the max
# is the largest value of each channel. An event without hits gives zeros for all three. Accumulated in float32 (a sum over
# thousands of hits would lose precision in bf16) and returned in the nodes' dtype; no parameters, so it compiles like the
# n2t core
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


class CheRPFourierSlot(nn.Module):
    def __init__(
        self,
        in_channels,
        hidden_channels,
        out_channels,
        pos_fourier_bands=8, ##sin/cos(2^k pi x), k < bands, per position axis appended to the node-encoder input
                             ##(6 * bands channels); positions min-max normalised to [0, 1], so 8 bands go down
                             ##to a ~1 m wavelength with +-3300 cm normalisation
        pos_cols=(2, 3, 4), ##columns of data.x holding the normalised x, y, z
        time_fourier_bands=11, ##sin/cos(2^k pi t), k < bands, of the normalised hit time, appended to the node-encoder
                               ##input (2 * bands channels); with 1350 ns per unit, 11 bands go from 2700 ns to ~2.6 ns
        time_col=0, ##column of data.x holding the normalised hit time
        pool_n_ref=500, ##typical number of hits in an event (set it from the training median): the summed final nodes are
                        ##divided by this constant before the projection, so that the pooled token starts O(1)
        block_size=64, ##hits per block of the blocked layout: the padding is below block_size slots per event (about 1% of
                       ##the slots at 64 for ~3000-hit events); 64 was the fastest of 32, 64, 128 and 256 in the layer benchmark
        num_layers=4,
        num_heads=4,
        num_tokens=6,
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
        self.total_tokens          = num_tokens + self.num_special_tokens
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

        token_init = torch.empty(num_tokens, hidden_channels)
        nn.init.orthogonal_(token_init)
        self.register_buffer('token_embed', token_init)   # frozen: fixed orthogonal basis, never trained

        self.cls_token = nn.Parameter(torch.zeros(1, hidden_channels))
        nn.init.normal_(self.cls_token, std=0.02)
        ## initialise cls token with scale features (nhits, total_charge) if enabled; else zero vector
        if self.use_global_token:
            global_dim = int(use_nhits) + int(use_event_total_charge)
            self.global_token_proj = nn.Linear(global_dim, hidden_channels) ##single learned projection

        self.pos_fourier_bands = pos_fourier_bands
        self.pos_cols = list(pos_cols)
        self.time_fourier_bands = time_fourier_bands
        self.time_col = time_col
        ## node encoder for PMT features + their position and time Fourier features: NodeEncoder's
        ## Linear -> GELU -> norm -> Linear, with the model's norm
        self.encoder = nn.Sequential(
                nn.Linear(in_channels + 6 * pos_fourier_bands + 2 * time_fourier_bands, hidden_channels),
                nn.GELU(),
                make_norm(norm_type, hidden_channels),
                nn.Linear(hidden_channels, hidden_channels))
        ## Final regression/classifcation head
        self.head = nn.Sequential(
                make_norm(norm_type, hidden_channels),
                nn.Linear(hidden_channels, hidden_channels),
                nn.ReLU(),
                nn.Linear(hidden_channels, out_channels, bias=True))
        ##Node to token operation: softmax average of the nodes' values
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
    ##combine tokens (CLS + hint + latent) with optional global features (nhits, tot_charge) for input to the token transformer
    def get_tokens(self, data, batch, hints, batch_size):
        base_toks = self.token_embed.unsqueeze(0).expand(batch_size, -1, -1)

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

        all_tokens = torch.cat([cls, hints, base_toks], dim=1)   # CLS (hint-initialised, if enabled) at slot 0, then the hint tokens
        return all_tokens.reshape(batch_size * self.total_tokens, -1)

    def forward(self, data):
        x, batch   = data.x, data.batch
        num_nodes  = x.size(0)
        batch_size = data.num_graphs
        ## Encode nodes from data inputs and the Fourier features of their positions and times
        freqs = math.pi * 2.0 ** torch.arange(self.pos_fourier_bands, device=x.device, dtype=x.dtype)
        angles = x[:, self.pos_cols].unsqueeze(-1) * freqs                      # (N, 3, bands)
        fourier = torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1).flatten(1)
        time_freqs = math.pi * 2.0 ** torch.arange(self.time_fourier_bands, device=x.device, dtype=x.dtype)
        time_angles = x[:, self.time_col:self.time_col + 1] * time_freqs        # (N, time bands)
        time_fourier = torch.cat([torch.sin(time_angles), torch.cos(time_angles)], dim=-1)
        nodes = self.encoder(torch.cat([x, fourier, time_fourier], dim=1))
        ##Optional dropout on nodes (for regularization and robustness)
        if self.training and self.node_dropout > 0.0:
            mask = torch.bernoulli(
                torch.full((num_nodes, 1), 1.0 - self.node_dropout, device=nodes.device)
            )
            nodes = nodes * mask
        ##Blocked layout, built once and shared by every layer: each event's hits in blocks of block_size, the last block of
        ##an event padded with empty slots; the hit states stay in it through the whole network
        slot, block_event, valid = block_layout(batch, batch_size, self.block_size)
        nodes = nodes.new_zeros((valid.numel(), self.hidden_channels)).index_copy(0, slot, nodes)
        #Get latent tokens (cls + latent tokens)
        ##Hint tokens: the sum, mean and max pools of the encoded hits (before any layer), each projected to a token and placed
        ##right after the CLS
        hints = self.pre_pool_proj(self.pool_core(nodes, valid, block_event, batch_size))
        tokens = self.get_tokens(data, batch, hints, batch_size)
        ##Pre-layers: token transformer blocks over the CLS and the hint tokens only before the first n2t; the latents stay
        ##as they are, so their layer-0 queries are the same in every event
        tokens_seq = tokens.view(batch_size, self.total_tokens, -1)
        specials = tokens_seq[:, :self.num_special_tokens]
        for layer in self.pre_token_transformers:
            specials = layer(specials)
        tokens = torch.cat([specials, tokens_seq[:, self.num_special_tokens:]], dim=1).reshape(-1, self.hidden_channels)
        token_layer_idx = 0 ##Handles the case where each layer has multiple token transformer invocations (weight-tied or not)
        for i in range(self.num_layers):
            ##n2t pass: each token averages over all nodes in its event (cls token excluded)
            tokens = self.n2t_layers[i](tokens, nodes, valid, block_event, batch_size, self.num_special_tokens)
            ##Grab the tokens
            tokens_seq = tokens.view(batch_size, self.total_tokens, -1)
            ##Handle t2t passes (weight-tied or not) -- CLS token is included in the t2t passes
            for _ in range(self.token_layers_per_step[i]):
                if self.shared_token_transformer:
                    tokens_seq = self.token_transformer(tokens_seq)
                else:
                    tokens_seq = self.token_transformers[token_layer_idx](tokens_seq)
                    token_layer_idx += 1
            tokens = tokens_seq.reshape(-1, self.hidden_channels)

            if i < self.num_layers - 1: ##skip t2n on the last layer, since the CLS token is used for the final readout
                # dense gather: every node attends all of its event's latent tokens (CLS and hint tokens excluded)
                node_kv_toks = tokens_seq[:, self.num_special_tokens:, :] ##excludes the cls and hint tokens
                nodes = self.t2n_layers[i](nodes, node_kv_toks, valid, block_event)

        token_out = tokens.view(batch_size, self.total_tokens, -1)

        # Diagnostic only -- plain instance attributes, not buffers/parameters, so they
        # never touch state_dict() and a checkpoint trained with this present loads
        # identically to one without it. Pulled by the engine for wandb logging when
        # present (hasattr-gated there); the base model's weights are unaffected either
        # way, and forward() behaves the same whether or not anything reads these after.
        with torch.no_grad():
            token_norm = F.normalize(token_out, p=2, dim=-1)
            sim = torch.bmm(token_norm, token_norm.transpose(1, 2)).mean(dim=0)
            sim.fill_diagonal_(0)
            self.token_sim        = sim.sum(dim=-1) / (self.total_tokens - 1)
            self.token_sim_matrix = sim

        ##sum, mean and max pools of the final hit nodes (after the last t2n), real slots only, as three more tokens for the
        ##end layers; accumulated in float32 inside the compiled pool core, which hands back the nodes' dtype for the
        ##projections. The sum is not divided by the event's hit count, so it carries the event's size. The CLS stays at slot 0
        pool_tokens = self.pool_proj(self.pool_core(nodes, valid, block_event, batch_size))
        token_out = torch.cat([token_out, pool_tokens], dim=1)

        for layer in self.transformerend_layers:
            token_out = layer(token_out)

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

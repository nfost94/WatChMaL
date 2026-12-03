import math
import torch
import torch.nn as nn
import torch.nn.functional as F
'''
CheRPBlocked: the standard CheRP (watchmal/model/cherp.py), the Cherenkov Ring Perceiver, with the hits in a blocked layout
instead of edge lists, so the n2t and t2n steps are batched matmuls and softmax pieces in native torch (no gather and
scatter over the nodes x tokens edges, no custom kernels), which keeps the model exportable, and with the norm as an
option: norm_type 'layernorm', as CheRP, or 'dyt'.

The model is CheRP's: the encoded hits; the CLS plus num_tokens latent tokens (the latents a frozen orthogonal basis); n2t,
where each latent token takes the softmax average of the values over all the hits of its event (the CLS has no hits to
attend); the token self-attention (one shared block or one per call); t2n, where every hit reads its event's latent tokens
(the CLS excluded); the end layers over all the tokens; and the head on the CLS. CheRP's optional global hint (n_hits and
event_total_charge into the CLS) is kept. CheRP's cosine_attention option is not. No Fourier features and no pooled tokens.
The parameter names are CheRP's (the node encoder is a module with a .net, like NodeEncoder), so with norm_type 'layernorm' a
CheRP checkpoint should load strict; the function is CheRP's. That is not checked.

Blocked layout: after the encoder each event's hits are cut into blocks of block_size consecutive hits and the last block
of an event is padded with empty slots (fewer than block_size per event, about 1% of the slots at 64 for events of ~3000
hits), so the hit states are a (blocks * block_size, hidden) tensor kept in this layout through the whole network. The padded
slots are never updated and are masked out of the n2t softmax. n2t: per block one batched matmul gives the scores of the
event's tokens against its hits, the softmax is done in pieces per block (max, exp, sum, weighted sum of values) and the
pieces are added up per event with a small scatter over blocks. t2n: per block one batched matmul against the event's token
keys and values and a plain softmax over the tokens. The attention is still over the whole event, the blocks only split the
arithmetic. The softmax pieces are accumulated in float32. The weights of a token sum to 1, so n2t says nothing of how much
matched: the scale of the event reaches the CLS only through the global hint, if it is on.

norm_type sets every norm (node encoder, n2t, t2n, token blocks, head): 'layernorm', as CheRP, or 'dyt', Dynamic Tanh
(Zhu et al. 2025, Transformers without Normalization): gamma * tanh(alpha x) + beta per channel, alpha one learned scalar,
which keeps a hit's size where LayerNorm rescales every hit to the same size (as cherp_window_dyt.py).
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

# NodeEncoder's Linear -> GELU -> norm -> Linear, with the model's norm (a module with a .net, so that the parameter names are
# NodeEncoder's)
class HitEncoder(nn.Module):
    def __init__(self, in_channels, hidden_channels, norm_type):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_channels, hidden_channels),
            nn.GELU(),
            make_norm(norm_type, hidden_channels),
            nn.Linear(hidden_channels, hidden_channels))

    def forward(self, x):
        return self.net(x)


class CheRPBlocked(nn.Module):
    def __init__(
        self,
        in_channels,
        hidden_channels,
        out_channels,
        block_size=64, ##hits per block of the blocked layout: the padding is below block_size slots per event (about 1% of
                       ##the slots at 64 for ~3000-hit events); 64 was the fastest of 32, 64, 128 and 256 in the layer benchmark
        num_layers=4,
        num_heads=4,
        num_tokens=6,
        num_end_layers=2,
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
        self.num_special_tokens    = 1   # CLS only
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

        self.encoder = HitEncoder(in_channels, hidden_channels, norm_type)  # node encoder for PMT features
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
    ##combine tokens (CLS + latent) with optional global features (nhits, tot_charge) for input to the token transformer
    def get_tokens(self, data, batch, batch_size):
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

        all_tokens = torch.cat([cls, base_toks], dim=1)   # CLS (hint-initialised, if enabled) at slot 0
        return all_tokens.reshape(batch_size * self.total_tokens, -1)

    def forward(self, data):
        x, batch   = data.x, data.batch
        num_nodes  = x.size(0)
        batch_size = data.num_graphs
        ## Encode nodes from data inputs
        nodes = self.encoder(x)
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
        tokens = self.get_tokens(data, batch, batch_size)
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
                # dense gather: every node attends all of its event's tokens (CLS excluded)
                node_kv_toks = tokens_seq[:, self.num_special_tokens:, :] ##exlcudes the cls token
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

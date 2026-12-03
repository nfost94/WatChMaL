import math
import torch
import torch.nn as nn
import torch.nn.functional as F
'''
CheRPFourierFlash: CheRPFourierPrePool (watchmal/model/cherp_fourier_prepool.py) with the hits as a flat list and the n2t and
t2n attention done by the varlen flash kernel, instead of the blocked layout with the softmax in pieces. No torch.compile.

The model is CheRPFourierPrePool's, with the same parameters and parameter names, so a CheRPFourierPrePool checkpoint should
load strict and give the same outputs up to the bfloat16 rounding of the attention (not checked):
- the encoder input: each hit's features (time, charge, x, y, z), sin/cos(2^k pi x) of its min-max normalised position for
  k < pos_fourier_bands, sin/cos(2^k pi t) of its normalised time for k < time_fourier_bands;
- the optional global hint (n_hits and event_total_charge into the CLS);
- three hint tokens after the CLS from the sum (/ pool_n_ref), mean and max pools of the encoded hits, each through its own
  Linear, and num_pre_layers token blocks over the CLS and hint tokens only before the first n2t;
- per layer: n2t (each latent token takes the softmax average of its event's hits, the CLS and hint tokens take nothing),
  the token blocks, and t2n (each hit reads its event's latent tokens), with the last layer skipping t2n;
- three more pooled tokens from the final hits for the end layers; the head on the CLS.

Layout: the hits stay a flat (N, hidden) list (PyG batches are sorted by event), and the attention gets the per-event
cumulative lengths, int32: hit_cu = cumsum(n_hits) for the hits and tok_cu = arange(B + 1) * num_tokens for the latent
tokens. n2t is the kernel with the latent tokens as queries (tok_cu) and the hits as keys and values (hit_cu); t2n is the
reverse. The softmax over an event's hits is the kernel's, so nothing is padded and nothing is split into blocks. The pools
are per-event reductions over the flat hits (index_add for the sum, scatter_reduce amax for the max), in float32.

The kernel is torch.ops.aten._flash_attention_forward, called directly: its backward to q, k and v is registered in torch's
derivatives.yaml. Going through F.scaled_dot_product_attention on jagged nested tensors does not train in torch 2.2 (the
jagged path runs the kernel on the detached buffer; see hit_transformer.py). The op is private API (aten._*), so a torch
upgrade can change its signature. Flash needs half precision, a head dim that is a multiple of 8 and <= 256, and sm80+; q, k
and v are cast to bfloat16 for it (the graph engines run in float32), everything else is float32. It also takes no
zero-length sequence, so an event without hits raises an error here (CheRPFourierPrePool gave such an event's latent tokens
nothing to read).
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


def check_head_dim(hidden_channels, num_heads):
    assert hidden_channels % num_heads == 0
    head_dim = hidden_channels // num_heads
    assert head_dim % 8 == 0 and head_dim <= 256, "flash needs a head dim that is a multiple of 8 and <= 256"
    return head_dim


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


def hit_layout(batch, num_events, num_tokens):
    """
    The per-event lengths of a batch whose hits are sorted by event, for the kernel.
    Returns counts (B,), the hits of each event; hit_cu (B + 1,) int32, the start of each event's hits and the total;
    tok_cu (B + 1,) int32, the same for the num_tokens latent tokens of each event; max_hits, the most hits in an event (int).
    """
    counts = torch.bincount(batch, minlength=num_events)
    hit_cu = F.pad(torch.cumsum(counts, 0), (1, 0)).to(torch.int32)
    tok_cu = (torch.arange(num_events + 1, device=batch.device) * num_tokens).to(torch.int32)
    max_hits, min_hits = torch.stack([counts.max(), counts.min()]).tolist()   ##the one host sync, shared by every layer
    if min_hits == 0:
        raise ValueError("CheRPFourierFlash: an event in the batch has no hits; the flash kernel takes no zero-length "
                         "sequence")
    return counts, hit_cu, tok_cu, max_hits


def varlen_attention(q, k, v, cu_q, cu_k, max_q, max_k, dropout_p):
    """
    Softmax attention within each event: q (rows_q, heads, head_dim), k and v (rows_k, heads, head_dim), the events' rows one
    after another as cu_q and cu_k say. In bfloat16 in the kernel, returned in q's dtype. The kernel always applies
    dropout_p, so the caller passes 0 outside training.
    """
    scale = 1.0 / math.sqrt(q.size(-1))
    out = torch.ops.aten._flash_attention_forward(
        q.to(torch.bfloat16).contiguous(), k.to(torch.bfloat16).contiguous(), v.to(torch.bfloat16).contiguous(),
        cu_q, cu_k, max_q, max_k, dropout_p, False, False, scale=scale)[0]
    return out.to(q.dtype)


## Dense latent token -> node attention (t2n): every hit attends the latent tokens of its own event
class DenseTokenAttentionLayer(nn.Module):
    def __init__(self, hidden_channels, num_heads=4, dropout=0.0, pre_norm=False, norm_type='layernorm'):
        super().__init__()
        self.hidden    = hidden_channels
        self.num_heads = num_heads
        self.head_dim  = check_head_dim(hidden_channels, num_heads)
        self.dropout   = dropout
        self.pre_norm  = pre_norm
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

    def forward(self, query_x, kv_tokens, hit_cu, tok_cu, max_hits):
        # query_x: (N, hidden) the hit states; kv_tokens: (batch_size, num_tokens, hidden) the latent tokens
        batch_size, num_tokens, _ = kv_tokens.shape

        if self.pre_norm:
            mlp_query = self.norm_q(query_x)
            kv_in     = self.norm_kv(kv_tokens)
        else:
            mlp_query = query_x
            kv_in     = kv_tokens

        Q = self.q_proj(mlp_query).view(-1, self.num_heads, self.head_dim)
        K = self.k_proj(kv_in).reshape(batch_size * num_tokens, self.num_heads, self.head_dim)
        V = self.v_proj(kv_in).reshape(batch_size * num_tokens, self.num_heads, self.head_dim)

        agg = varlen_attention(Q, K, V, hit_cu, tok_cu, max_hits, num_tokens,
                               self.dropout if self.training else 0.0).reshape(query_x.size(0), -1)   # (N, hidden)

        combined = torch.cat([mlp_query, agg], dim=-1)
        x_out    = self.mlp_l2(F.gelu(self.mlp_l1(combined)))

        if self.training and self.dropout > 0:
            x_out = F.dropout(x_out, p=self.dropout)

        if self.pre_norm:
            return query_x + x_out
        return self.norm(query_x + x_out)


##For node -> token attention (n2t): each latent token takes the softmax average of its event's hits
class AttentionLayer(nn.Module):
    def __init__(self, hidden_channels, num_heads=4, dropout=0.0, pre_norm=False, norm_type='layernorm'):
        super().__init__()
        self.hidden    = hidden_channels
        self.num_heads = num_heads
        self.head_dim  = check_head_dim(hidden_channels, num_heads)
        self.dropout   = dropout
        self.pre_norm  = pre_norm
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

    def forward(self, query_x, kv_x, hit_cu, tok_cu, max_hits, batch_size, num_special_tokens):
        # query_x: (batch_size * total_tokens, hidden), the CLS, hint and latent tokens of each event;
        # kv_x: (N, hidden), the hit states
        if self.pre_norm:
            mlp_query = self.norm_q(query_x)
            kv_in     = self.norm_kv(kv_x)
        else:
            mlp_query = query_x
            kv_in     = kv_x

        ##the latent tokens' queries; the CLS and hint tokens have no hits to attend
        Q = self.q_proj(mlp_query).view(batch_size, -1, self.num_heads, self.head_dim)[:, num_special_tokens:]
        num_tokens = Q.size(1)
        Q = Q.reshape(batch_size * num_tokens, self.num_heads, self.head_dim)
        K = self.k_proj(kv_in).view(-1, self.num_heads, self.head_dim)
        V = self.v_proj(kv_in).view(-1, self.num_heads, self.head_dim)

        token_agg = varlen_attention(Q, K, V, tok_cu, hit_cu, num_tokens, max_hits,
                                     self.dropout if self.training else 0.0)          # (batch_size * num_tokens, heads, head_dim)
        token_agg = token_agg.reshape(batch_size, num_tokens, -1)
        agg = torch.cat([token_agg.new_zeros((batch_size, num_special_tokens, token_agg.size(-1))), token_agg], dim=1)
        agg = agg.reshape(query_x.size(0), -1)

        ##the CLS and hint tokens take nothing and keep their state
        received = agg.abs().sum(dim=-1, keepdim=True) > 0

        combined = torch.cat([mlp_query, agg], dim=-1)
        x_out    = self.mlp_l2(F.gelu(self.mlp_l1(combined)))

        if self.training and self.dropout > 0:
            x_out = F.dropout(x_out, p=self.dropout)

        if self.pre_norm:
            return torch.where(received, query_x + x_out, query_x)
        return torch.where(received, self.norm(query_x + x_out), query_x)


def pool_hits(nodes, batch, counts, batch_size, n_ref):
    """
    Sum, mean and max pools of the hit nodes per event, stacked as (events, 3, hidden) in that order. The sum is scaled by
    1 / n_ref and keeps the event's size; the mean is the sum over the event's hit count; the max is the largest value of
    each channel. Accumulated in float32 (a sum over thousands of hits would lose precision in bf16), returned in the nodes'
    dtype.
    """
    x = nodes.float()
    summed = x.new_zeros((batch_size, x.size(-1))).index_add(0, batch, x)
    count  = counts.to(torch.float32).unsqueeze(1)
    maxed  = x.new_full((batch_size, x.size(-1)), float('-inf'))
    maxed  = maxed.scatter_reduce(0, batch[:, None].expand_as(x), x, 'amax')
    pooled = torch.stack([summed / n_ref, summed / count.clamp_min(1.0), maxed], dim=1)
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


class CheRPFourierFlash(nn.Module):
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
        self.pool_n_ref            = pool_n_ref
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
            AttentionLayer(hidden_channels, num_heads, dropout, pre_norm=pre_norm, norm_type=norm_type)
            for _ in range(num_layers)
        ])
        ##Dense token to node operation
        self.t2n_layers = nn.ModuleList([
            DenseTokenAttentionLayer(hidden_channels, num_heads, dropout, pre_norm=pre_norm, norm_type=norm_type)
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
        ## Sum, mean and max pools of the hit nodes, each pool with its own projection to a token: the final nodes give three
        ## more tokens for the end layers, the encoded nodes give the three hint tokens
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
        ##Per-event lengths for the kernel, built once and shared by every layer; the hits stay a flat list
        counts, hit_cu, tok_cu, max_hits = hit_layout(batch, batch_size, self.num_tokens)
        ##Hint tokens: the sum, mean and max pools of the encoded hits (before any layer), each projected to a token and placed
        ##right after the CLS
        hints = self.pre_pool_proj(pool_hits(nodes, batch, counts, batch_size, self.pool_n_ref))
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
            ##n2t pass: each latent token averages over all hits in its event (CLS and hint tokens excluded)
            tokens = self.n2t_layers[i](tokens, nodes, hit_cu, tok_cu, max_hits, batch_size, self.num_special_tokens)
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
                # every hit attends all of its event's latent tokens (CLS and hint tokens excluded)
                node_kv_toks = tokens_seq[:, self.num_special_tokens:, :] ##excludes the cls and hint tokens
                nodes = self.t2n_layers[i](nodes, node_kv_toks, hit_cu, tok_cu, max_hits)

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

        ##sum, mean and max pools of the final hit nodes (after the last t2n), as three more tokens for the end layers,
        ##accumulated in float32. The sum is not divided by the event's hit count, so it carries the event's size. The CLS
        ##stays at slot 0
        pool_tokens = self.pool_proj(pool_hits(nodes, batch, counts, batch_size, self.pool_n_ref))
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

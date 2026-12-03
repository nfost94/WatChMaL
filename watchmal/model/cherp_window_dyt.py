import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.utils import softmax
'''
CheRP: Cherenkov Ring Perceiver, with windowed (local) and global tokens.
A refinement of CLSGAT with a Perceiver/Set Transformer-style token bottleneck; the sparse/dense attention
core is torch-compiled (optional) to process many thousands of PMTs per event.

Windows (as NeuralNetworks_Software's CheRP_win): each event's hits are ranked along a 3D Hilbert curve through
their PMT positions (x's last three columns, computed here on the fly, so every RandomCylindricalTransform
rotation gives a new ordering) and cut into num_tokens / 2 equal-count sections by rank. Each hit writes to its
section's token and to the token of the section offset by half a section, so nothing is hard-cut at a boundary.
Equal counts make each window's footprint on the detector a measure of the event's light, with no global hint.
Alongside the num_tokens window tokens there are num_global_tokens global tokens. layer_types sets each layer's
n2t: 'local', each window token reads its windows' hits; 'global', each global token reads every hit, as CheRP's
tokens do (a few global reads, not every token's, to keep the compute down). Each layer has its own n2t weights.
Every layer then has the token self-attention over all tokens, mixing the two kinds, and t2n, where each hit reads
back its two window tokens and all the global tokens.
The CLS readout is CheRP's.

Every LayerNorm (node encoder, n2t, t2n, token blocks, head) is Dynamic Tanh instead (Zhu et al. 2025,
Transformers without Normalization): gamma * tanh(alpha x) + beta per channel, alpha one learned scalar. LayerNorm
rescales each hit's (and token's) vector to a fixed size, so a hit's charge survives only as a pattern across
channels and a size can't add up over hits; DyT squashes each channel on its own and keeps the size, roughly
linear in tanh's range and compressed like a log beyond it.
'''
HILBERT_BITS = 10      # positions quantised to 2^10 per axis over the normalised [0, 1] range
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


def _dyt(x, alpha, weight, bias):
    # DynamicTanh's forward on parameters passed in, for the compiled cores
    return torch.tanh(alpha * x) * weight + bias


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
##Latent Transformer Block (t2t) for the latent tokens; can be shared across all layers or not
class TokenTransformerBlock(nn.Module):
    def __init__(self, hidden_channels, num_heads, dropout=0.0, pre_norm=False):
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
        self.norm1 = DynamicTanh(hidden_channels)
        self.norm2 = DynamicTanh(hidden_channels)

    def forward(self, x):
        if self.pre_norm:
            h = self.norm1(x)
            attn_out, _ = self.attn(h, h, h)
            x = x + attn_out
            return x + self.mlp(self.norm2(x))
        attn_out, _ = self.attn(x, x, x)
        x = self.norm1(x + attn_out)
        return self.norm2(x + self.mlp(x))



# Dense token-attention core (t2n direction only): each node over its own fixed set of tokens
class DenseTokenLayerCore(nn.Module):
    def __init__(self, hidden_channels, num_heads, scale, dropout, pre_norm=False):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = hidden_channels // num_heads
        self.scale = scale
        self.dropout = dropout
        self.pre_norm = pre_norm

    def forward(self, Q, K, V, query_x, mlp_query, tok_idx,
                mlp_weight1, mlp_bias1, mlp_weight2, mlp_bias2,
                norm_alpha, norm_weight, norm_bias):
        K_n = K[tok_idx]
        V_n = V[tok_idx]

        attn_scores  = (Q.unsqueeze(1) * K_n).sum(dim=-1) / self.scale
        attn_weights = F.softmax(attn_scores, dim=1)

        if self.training and self.dropout > 0:
            attn_weights = F.dropout(attn_weights, p=self.dropout)

        weighted_v = V_n * attn_weights.unsqueeze(-1)
        weighted_v = weighted_v.reshape(weighted_v.size(0), weighted_v.size(1), -1)
        agg = weighted_v.sum(dim=1)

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
            normed = _dyt(query_x + x_out, norm_alpha, norm_weight, norm_bias)
            out = torch.where(received, normed, query_x)
        return out

## For dense token -> node attention: each node reads its tok_idx row of tokens (a fixed number per node)
class DenseTokenAttentionLayer(nn.Module):
    def __init__(self, hidden_channels, num_heads=4, dropout=0.0, pre_norm=False, use_compile=True):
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
            self.norm_q  = DynamicTanh(hidden_channels)
            self.norm_kv = DynamicTanh(hidden_channels)
        else:
            self.norm = DynamicTanh(hidden_channels)

    def forward(self, query_x, kv_tokens, tok_idx):
        # query_x: (N, hidden) nodes; kv_tokens: (batch_size * total_tokens, hidden); tok_idx: (N, per node)
        num_query = query_x.size(0)
        num_kv = kv_tokens.size(0)

        if self.pre_norm:
            mlp_query = self.norm_q(query_x)
            kv_in     = self.norm_kv(kv_tokens)
            norm_alpha, norm_weight, norm_bias = None, None, None
        else:
            mlp_query = query_x
            kv_in     = kv_tokens
            norm_alpha, norm_weight, norm_bias = self.norm.alpha, self.norm.weight, self.norm.bias

        Q = self.q_proj(mlp_query).view(num_query, self.num_heads, self.head_dim)
        K = self.k_proj(kv_in).view(num_kv, self.num_heads, self.head_dim)
        V = self.v_proj(kv_in).view(num_kv, self.num_heads, self.head_dim)

        out = self.core(
            Q, K, V, query_x, mlp_query, tok_idx,
            self.mlp_l1.weight, self.mlp_l1.bias,
            self.mlp_l2.weight, self.mlp_l2.bias,
            norm_alpha, norm_weight, norm_bias,
        )

        return out

class CompiledLayerCore(nn.Module):
    def __init__(self, hidden_channels, num_heads, scale, dropout, use_cosine=False, pre_norm=False):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = hidden_channels // num_heads
        self.scale = scale
        self.dropout = dropout
        self.use_cosine = use_cosine
        self.pre_norm = pre_norm

    def forward(self, Q, K, V, query_x, mlp_query, row, col, num_query,
                mlp_weight1, mlp_bias1, mlp_weight2, mlp_bias2,
                norm_alpha, norm_weight, norm_bias):
        q_row = Q[row]
        k_col = K[col]
        v_col = V[col]

        if self.use_cosine:
            attn_weights = (F.normalize(q_row, dim=-1) * F.normalize(k_col, dim=-1)).sum(dim=-1)
        else:
            attn_scores  = (q_row * k_col).sum(dim=-1) / self.scale
            attn_weights = softmax(attn_scores, index=row, num_nodes=num_query)

        if self.training and self.dropout > 0:
            attn_weights = F.dropout(attn_weights, p=self.dropout)

        weighted_v = v_col * attn_weights.unsqueeze(-1)

        agg = torch.zeros((num_query, self.num_heads * self.head_dim),
                          device=query_x.device, dtype=query_x.dtype)
        agg.index_add_(0, row, weighted_v.view(-1, self.num_heads * self.head_dim))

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
            normed = _dyt(query_x + x_out, norm_alpha, norm_weight, norm_bias)
            out = torch.where(received, normed, query_x)
        return out
##For sparse node -> token attention (variable nodes per token)
class AttentionLayer(nn.Module):
    def __init__(self, hidden_channels, num_heads=4, dropout=0.0, use_cosine=False, pre_norm=False, use_compile=True):
        super().__init__()
        assert hidden_channels % num_heads == 0
        self.hidden   = hidden_channels
        self.num_heads = num_heads
        self.head_dim  = hidden_channels // num_heads
        self.scale     = math.sqrt(self.head_dim)
        self.dropout   = dropout
        self.use_cosine = use_cosine
        self.pre_norm  = pre_norm
        core = CompiledLayerCore(hidden_channels, num_heads, self.scale, dropout, use_cosine, pre_norm)
        self.core = torch.compile(core) if use_compile else core
        self.q_proj = nn.Linear(hidden_channels, hidden_channels, bias=False)
        self.k_proj = nn.Linear(hidden_channels, hidden_channels, bias=False)
        self.v_proj = nn.Linear(hidden_channels, hidden_channels, bias=False)
        self.mlp_l1 = nn.Linear(2 * hidden_channels, hidden_channels)
        self.mlp_l2 = nn.Linear(hidden_channels, hidden_channels)
        if pre_norm:
            self.norm_q  = DynamicTanh(hidden_channels)
            self.norm_kv = DynamicTanh(hidden_channels)
        else:
            self.norm = DynamicTanh(hidden_channels)

    def forward(self, query_x, kv_x, edge_index):
        row, col = edge_index
        num_query = query_x.size(0)
        num_kv    = kv_x.size(0)

        if self.pre_norm:
            mlp_query = self.norm_q(query_x)
            kv_in     = self.norm_kv(kv_x)
            norm_alpha, norm_weight, norm_bias = None, None, None
        else:
            mlp_query = query_x
            kv_in     = kv_x
            norm_alpha, norm_weight, norm_bias = self.norm.alpha, self.norm.weight, self.norm.bias

        Q = self.q_proj(mlp_query).view(num_query, self.num_heads, self.head_dim)
        K = self.k_proj(kv_in).view(num_kv, self.num_heads, self.head_dim)
        V = self.v_proj(kv_in).view(num_kv, self.num_heads, self.head_dim)

        out = self.core(
            Q, K, V, query_x, mlp_query, row, col, num_query,
            self.mlp_l1.weight, self.mlp_l1.bias,
            self.mlp_l2.weight, self.mlp_l2.bias,
            norm_alpha, norm_weight, norm_bias,
        )

        return out

class CheRPWindowDyT(nn.Module):
    def __init__(
        self,
        in_channels,
        hidden_channels,
        out_channels,
        num_layers=4,
        num_heads=4,
        num_tokens=32, ##windowed tokens: even (paired primary / half-section-offset windows)
        num_global_tokens=2, ##tokens that attend over every hit (in 'global' layers), alongside the windowed ones
        layer_types=('local', 'local', 'global', 'global'), ##each layer's n2t: 'local' (windows) or 'global'
        num_end_layers=2,
        token_layers_per_step=1,
        use_nhits=False,
        use_event_total_charge=False,
        dropout=0.0, ##dropout on attention and MLP layers
        node_dropout=0.0, ##drop out on node features before token attention; regularization and robustness
        cosine_attention=False, ##Optional alternative to dot-product attention handles energy/momentum regression better without scale (nhits/totq) hint
        pre_norm=False, ##For shallow networks, pre_norm is not needed and can underfit; for deeper networks, pre_norm is recommended to avoid gradient issues/stability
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
        self.num_global_tokens     = num_global_tokens
        self.total_tokens          = self.num_special_tokens + num_tokens + num_global_tokens   # CLS, windows, global
        self.node_dropout          = node_dropout
        self.global_feature_noise  = global_feature_noise
        self.pre_norm              = pre_norm
        self.shared_token_transformer = shared_token_transformer

        if isinstance(token_layers_per_step, int):
            self.token_layers_per_step = [token_layers_per_step] * num_layers
        else:
            assert len(token_layers_per_step) == num_layers
            self.token_layers_per_step = list(token_layers_per_step)

        token_init = torch.empty(num_tokens + num_global_tokens, hidden_channels)
        nn.init.orthogonal_(token_init)
        self.register_buffer('token_embed', token_init)   # frozen: fixed orthogonal basis, never trained

        self.cls_token = nn.Parameter(torch.zeros(1, hidden_channels))
        nn.init.normal_(self.cls_token, std=0.02)
        ## initialise cls token with scale features (nhits, total_charge) if enabled; else zero vector
        if self.use_global_token:
            global_dim = int(use_nhits) + int(use_event_total_charge)
            self.global_token_proj = nn.Linear(global_dim, hidden_channels) ##single learned projection

        ## node encoder for PMT features: NodeEncoder's Linear -> GELU -> norm -> Linear, DyT as the norm
        self.encoder = nn.Sequential(
                nn.Linear(in_channels, hidden_channels),
                nn.GELU(),
                DynamicTanh(hidden_channels),
                nn.Linear(hidden_channels, hidden_channels))
        ## Final regression/classifcation head
        self.head = nn.Sequential(
                DynamicTanh(hidden_channels),
                nn.Linear(hidden_channels, hidden_channels),
                nn.ReLU(),
                nn.Linear(hidden_channels, out_channels, bias=True))       
        ##Sparse node to token operation: the window tokens over their windows ('local') or the global tokens
        ##over every hit ('global')
        assert len(layer_types) == num_layers and set(layer_types) <= {'local', 'global'}
        assert num_global_tokens or 'global' not in layer_types, "'global' layers need num_global_tokens > 0"
        self.layer_types = list(layer_types)
        self.n2t_layers = nn.ModuleList([
            AttentionLayer(hidden_channels, num_heads, dropout, use_cosine=cosine_attention, pre_norm=pre_norm,
                            use_compile=use_compile)
            for _ in range(num_layers)
        ])
        ##Dense token to node operation: each hit reads back its two window tokens and the global tokens
        assert num_tokens % 2 == 0, "num_tokens must be even (paired overlapping windows)"
        self.t2n_layers = nn.ModuleList([
            DenseTokenAttentionLayer(hidden_channels, num_heads, dropout, pre_norm=pre_norm, use_compile=use_compile)
            for _ in range(num_layers - 1)
        ])
        self.hilbert_key = torch.compile(_hilbert_key, dynamic=True) if use_compile else _hilbert_key

        # shared: one weight-tied transformer reused every invocation; else one per invocation
        if shared_token_transformer:
            self.token_transformer = TokenTransformerBlock(hidden_channels, num_heads, dropout, pre_norm=pre_norm)
        else:
            total_token_layers = sum(self.token_layers_per_step)
            self.token_transformers = nn.ModuleList([
                TokenTransformerBlock(hidden_channels, num_heads, dropout, pre_norm=pre_norm)
                for _ in range(total_token_layers)
            ])
        ## Final transformer layers for refinement of the CLS readout
        self.transformerend_layers = nn.ModuleList([
            TokenTransformerBlock(hidden_channels, num_heads, dropout, pre_norm=pre_norm)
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
        #Get latent tokens (cls + latent tokens)
        tokens = self.get_tokens(data, batch, batch_size)
        ##windows: each hit's rank along the Hilbert curve within its event, then its primary section (even
        ##tokens) and the section offset by half a section (odd tokens)
        num_sections = self.num_tokens // 2
        node_ids     = torch.arange(num_nodes, device=nodes.device)
        counts       = torch.bincount(batch, minlength=batch_size)
        order        = torch.argsort(self.hilbert_key(x[:, -3:], batch))
        sorted_pos   = torch.empty_like(order)
        sorted_pos[order] = node_ids
        node_rank    = sorted_pos - (torch.cumsum(counts, 0) - counts)[batch]
        frac         = node_rank.float() / counts[batch].clamp(min=1).float()
        sec_a        = (frac * num_sections).long().clamp(max=num_sections - 1)
        sec_b        = (((frac + 0.5 / num_sections) % 1.0) * num_sections).long().clamp(max=num_sections - 1)
        first_window = batch * self.total_tokens + self.num_special_tokens
        ##global tokens: every hit, after the window tokens
        first_global = (first_window + self.num_tokens).unsqueeze(1)
        glob_token   = (first_global + torch.arange(self.num_global_tokens, device=nodes.device)).reshape(-1)
        edge_index_local  = torch.stack([torch.cat([first_window + 2 * sec_a, first_window + 2 * sec_b + 1]),
                                         torch.cat([node_ids, node_ids])], dim=0)   # query=token, kv=node
        edge_index_global = torch.stack([glob_token, node_ids.repeat_interleave(self.num_global_tokens)], dim=0)
        ##t2n: each hit's own tokens, (N, 2 + num_global_tokens): its two windows, then the global tokens
        node_tokens = torch.cat([(first_window + 2 * sec_a).unsqueeze(1), (first_window + 2 * sec_b + 1).unsqueeze(1),
                                 glob_token.view(num_nodes, self.num_global_tokens)], dim=1)
        token_layer_idx = 0 ##Handles the case where each layer has multiple token transformer invocations (weight-tied or not)
        for i in range(self.num_layers):
            ##n2t pass: the window tokens over their windows' nodes ('local') or the global tokens over all nodes
            ##in their event ('global'); the other tokens pass through (sparse attention) (cls token excluded)
            local = self.layer_types[i] == 'local'
            tokens = self.n2t_layers[i](tokens, nodes, edge_index_local if local else edge_index_global)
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
                # dense gather: each node reads back the two window tokens it wrote to and the global tokens
                nodes = self.t2n_layers[i](nodes, tokens, node_tokens)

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

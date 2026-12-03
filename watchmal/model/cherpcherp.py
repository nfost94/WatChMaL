import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.utils import softmax
from watchmal.model.node_encoder import NodeEncoder
'''
CheRPCheRP (multi-ring CheRP): CheRP's token-bottleneck encoder, used as a dense encoder of the hits, plus a
Mask2Former / Panda-Detector-style particle-query decoder that reads the enriched hits and
predicts, per query, a particle class (or no-object), a mask over the hits and per-particle
parameters. There is no CLS token and no transform-side n_hits / total-charge hint: each
particle's scale comes from inside the model, as mask-weighted sums over its own hits.
'''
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
        self.norm1 = nn.LayerNorm(hidden_channels)
        self.norm2 = nn.LayerNorm(hidden_channels)

    def forward(self, x):
        if self.pre_norm:
            h = self.norm1(x)
            attn_out, _ = self.attn(h, h, h)
            x = x + attn_out
            return x + self.mlp(self.norm2(x))
        attn_out, _ = self.attn(x, x, x)
        x = self.norm1(x + attn_out)
        return self.norm2(x + self.mlp(x))



# Dense token-attention core (t2n direction only)
class DenseTokenLayerCore(nn.Module):
    def __init__(self, hidden_channels, num_heads, scale, dropout, pre_norm=False):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = hidden_channels // num_heads
        self.scale = scale
        self.dropout = dropout
        self.pre_norm = pre_norm

    def forward(self, Q, K, V, query_x, mlp_query, batch,
                mlp_weight1, mlp_bias1, mlp_weight2, mlp_bias2,
                norm_weight, norm_bias):
        K_n = K[batch]
        V_n = V[batch]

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
            normed = F.layer_norm(query_x + x_out, (query_x.size(-1),), norm_weight, norm_bias)
            out = torch.where(received, normed, query_x)
        return out

## For dense latent token -> node attention (fixed tokens per node)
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
            self.norm_q  = nn.LayerNorm(hidden_channels)
            self.norm_kv = nn.LayerNorm(hidden_channels)
        else:
            self.norm = nn.LayerNorm(hidden_channels)

    def forward(self, query_x, kv_tokens, batch):
        # query_x: (N, hidden) nodes; kv_tokens: (batch_size, num_tokens, hidden)
        num_query = query_x.size(0)
        batch_size, num_tokens, _ = kv_tokens.shape

        if self.pre_norm:
            mlp_query = self.norm_q(query_x)
            kv_in     = self.norm_kv(kv_tokens)
            norm_weight, norm_bias = None, None
        else:
            mlp_query = query_x
            kv_in     = kv_tokens
            norm_weight, norm_bias = self.norm.weight, self.norm.bias

        Q = self.q_proj(mlp_query).view(num_query, self.num_heads, self.head_dim)
        K = self.k_proj(kv_in).view(batch_size, num_tokens, self.num_heads, self.head_dim)
        V = self.v_proj(kv_in).view(batch_size, num_tokens, self.num_heads, self.head_dim)

        out = self.core(
            Q, K, V, query_x, mlp_query, batch,
            self.mlp_l1.weight, self.mlp_l1.bias,
            self.mlp_l2.weight, self.mlp_l2.bias,
            norm_weight, norm_bias,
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
                norm_weight, norm_bias, mask_bias=None):
        q_row = Q[row]
        k_col = K[col]
        v_col = V[col]

        if self.use_cosine:
            attn_weights = (F.normalize(q_row, dim=-1) * F.normalize(k_col, dim=-1)).sum(dim=-1)
        else:
            attn_scores  = (q_row * k_col).sum(dim=-1) / self.scale
            if mask_bias is not None:   # (E, 1): log(p_owned + eps) per (query, hit) pair, shared across heads
                attn_scores = attn_scores + mask_bias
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
            normed = F.layer_norm(query_x + x_out, (query_x.size(-1),), norm_weight, norm_bias)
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
            self.norm_q  = nn.LayerNorm(hidden_channels)
            self.norm_kv = nn.LayerNorm(hidden_channels)
        else:
            self.norm = nn.LayerNorm(hidden_channels)

    def forward(self, query_x, kv_x, edge_index, mask_bias=None):
        row, col = edge_index
        num_query = query_x.size(0)
        num_kv    = kv_x.size(0)

        if self.pre_norm:
            mlp_query = self.norm_q(query_x)
            kv_in     = self.norm_kv(kv_x)
            norm_weight, norm_bias = None, None
        else:
            mlp_query = query_x
            kv_in     = kv_x
            norm_weight, norm_bias = self.norm.weight, self.norm.bias

        Q = self.q_proj(mlp_query).view(num_query, self.num_heads, self.head_dim)
        K = self.k_proj(kv_in).view(num_kv, self.num_heads, self.head_dim)
        V = self.v_proj(kv_in).view(num_kv, self.num_heads, self.head_dim)

        out = self.core(
            Q, K, V, query_x, mlp_query, row, col, num_query,
            self.mlp_l1.weight, self.mlp_l1.bias,
            self.mlp_l2.weight, self.mlp_l2.bias,
            norm_weight, norm_bias, mask_bias,
        )

        return out

class ParticleQueryDecoder(nn.Module):
    """
    Particle queries decoded from the enriched hits, one-way (the hits are not updated).

    Each layer: queries read their event's hits with the same sparse AttentionLayer as
    CheRP's n2t, then attend to each other with a TokenTransformerBlock. Masks are
    sigmoid(mask_embed(query) . hit), per hit in data.x order. Each layer's masks bias the
    next layer's cross-attention by log(p + eps) (detached), so a query mostly reads the
    hits it owns. Attention only averages, so the parameter head is also given the query's
    extensive scale: its mask-weighted hit count and a mask-weighted sum of a learned,
    positive per-hit weight (free to learn something like the hit's charge).
    """
    def __init__(self, hidden_channels, num_heads, num_queries, num_classes, particle_out_channels,
                 num_layers=3, dropout=0.0, pre_norm=False, use_compile=True, mask_bias_eps=1e-6):
        super().__init__()
        self.hidden_channels = hidden_channels
        self.num_queries = num_queries
        self.mask_bias_eps = mask_bias_eps

        query_init = torch.empty(num_queries, hidden_channels)
        nn.init.orthogonal_(query_init)
        self.query_embed = nn.Parameter(query_init)

        self.hit_norm = nn.LayerNorm(hidden_channels)
        self.cross_layers = nn.ModuleList([
            AttentionLayer(hidden_channels, num_heads, dropout, pre_norm=pre_norm, use_compile=use_compile)
            for _ in range(num_layers)
        ])
        self.self_layers = nn.ModuleList([
            TokenTransformerBlock(hidden_channels, num_heads, dropout, pre_norm=pre_norm)
            for _ in range(num_layers)
        ])

        self.hit_weight = nn.Linear(hidden_channels, 1)
        self.out_norm = nn.LayerNorm(hidden_channels)
        self.class_head = nn.Linear(hidden_channels, num_classes + 1)   # last index = no-object
        self.mask_embed = nn.Sequential(
            nn.Linear(hidden_channels, hidden_channels),
            nn.GELU(),
            nn.Linear(hidden_channels, hidden_channels),
        )
        self.param_head = nn.Sequential(
            nn.Linear(hidden_channels + 2, hidden_channels),
            nn.ReLU(),
            nn.Linear(hidden_channels, particle_out_channels),
        )

    def _predict(self, q_seq, hits, batch, hit_w):
        # q_seq: (B, Q, D); hits: (N, D); batch: (N,); hit_w: (N,)
        batch_size = q_seq.size(0)
        qn = self.out_norm(q_seq)
        logits = self.class_head(qn)                                                    # (B, Q, C+1)
        mask_logits = (hits.unsqueeze(1) * self.mask_embed(qn)[batch]).sum(dim=-1)     # (N, Q)
        m = torch.sigmoid(mask_logits)
        n_k = torch.zeros(batch_size, self.num_queries, device=hits.device, dtype=m.dtype).index_add_(0, batch, m)
        w_k = torch.zeros_like(n_k).index_add_(0, batch, m * hit_w.unsqueeze(1))
        scale = torch.stack([torch.log1p(n_k), torch.log1p(w_k)], dim=-1)               # (B, Q, 2)
        params = self.param_head(torch.cat([qn, scale], dim=-1))                       # (B, Q, P)
        return {'pred_logits': logits, 'pred_masks': mask_logits, 'pred_params': params}

    def forward(self, hits, batch, batch_size):
        hits = self.hit_norm(hits)
        hit_w = F.softplus(self.hit_weight(hits)).squeeze(-1)
        num_hits = hits.size(0)
        # query <- hit pairs within each event, hit-major so they line up with mask_logits.reshape(-1)
        hit_idx = torch.arange(num_hits, device=hits.device).repeat_interleave(self.num_queries)
        query_idx = (batch.unsqueeze(1) * self.num_queries
                     + torch.arange(self.num_queries, device=hits.device)).reshape(-1)
        edge_index = torch.stack([query_idx, hit_idx], dim=0)

        q_seq = self.query_embed.unsqueeze(0).expand(batch_size, -1, -1)
        preds = [self._predict(q_seq, hits, batch, hit_w)]
        for cross, self_attn in zip(self.cross_layers, self.self_layers):
            mask_bias = torch.log(torch.sigmoid(preds[-1]['pred_masks'].detach()) + self.mask_bias_eps).reshape(-1, 1)
            q = cross(q_seq.reshape(-1, self.hidden_channels), hits, edge_index, mask_bias=mask_bias)
            q_seq = self_attn(q.view(batch_size, self.num_queries, self.hidden_channels))
            preds.append(self._predict(q_seq, hits, batch, hit_w))

        out = dict(preds[-1])
        out['aux_outputs'] = preds[:-1]
        return out


class CheRPCheRP(nn.Module):
    def __init__(
        self,
        in_channels,
        hidden_channels,
        num_layers=4,
        num_heads=4,
        num_tokens=6,
        token_layers_per_step=1,
        dropout=0.0, ##dropout on attention and MLP layers
        node_dropout=0.0, ##drop out on node features before token attention; regularization and robustness
        cosine_attention=False, ##Optional alternative to dot-product attention handles energy/momentum regression better without scale (nhits/totq) hint
        pre_norm=False, ##For shallow networks, pre_norm is not needed and can underfit; for deeper networks, pre_norm is recommended to avoid gradient issues/stability
        shared_token_transformer=True, ##T2T latent trasnformer is shared across all layers (weight-tied) or not (one per layer)
        use_compile=True, ##torch.compile reduces VRAM usage and should retain speed, (feedback welcome)
        final_t2n=True, ##also run t2n on the last layer, so the hit embeddings read by the decoder are up to date
        num_queries=16, ##particle queries; must exceed the largest particle count per event
        num_classes=2, ##particle types, excluding the no-object class
        particle_out_channels=6, ##per-particle regression targets (e.g. momentum 3 + vertex 3)
        decoder_layers=3,
    ):
        super().__init__()
        self.final_t2n = final_t2n

        self.hidden_channels       = hidden_channels
        self.num_heads             = num_heads
        self.num_tokens            = num_tokens
        self.num_layers            = num_layers
        self.node_dropout          = node_dropout
        self.pre_norm              = pre_norm
        self.shared_token_transformer = shared_token_transformer

        if isinstance(token_layers_per_step, int):
            self.token_layers_per_step = [token_layers_per_step] * num_layers
        else:
            assert len(token_layers_per_step) == num_layers
            self.token_layers_per_step = list(token_layers_per_step)

        token_init = torch.empty(num_tokens, hidden_channels)
        nn.init.orthogonal_(token_init)
        self.token_embed = nn.Parameter(token_init)   # learned, orthogonally initialised

        self.encoder = NodeEncoder(in_channels, hidden_channels, activation='gelu')  # node encoder for PMT features
        ##Sparse node to token operation
        self.n2t_layers = nn.ModuleList([
            AttentionLayer(hidden_channels, num_heads, dropout, use_cosine=cosine_attention, pre_norm=pre_norm,
                            use_compile=use_compile)
            for _ in range(num_layers)
        ])
        ##Dense token to node operation
        self.t2n_layers = nn.ModuleList([
            DenseTokenAttentionLayer(hidden_channels, num_heads, dropout, pre_norm=pre_norm, use_compile=use_compile)
            for _ in range(num_layers if final_t2n else num_layers - 1)
        ])

        # shared: one weight-tied transformer reused every invocation; else one per invocation
        if shared_token_transformer:
            self.token_transformer = TokenTransformerBlock(hidden_channels, num_heads, dropout, pre_norm=pre_norm)
        else:
            total_token_layers = sum(self.token_layers_per_step)
            self.token_transformers = nn.ModuleList([
                TokenTransformerBlock(hidden_channels, num_heads, dropout, pre_norm=pre_norm)
                for _ in range(total_token_layers)
            ])
        ## Particle-query decoder on the enriched hits
        self.particle_decoder = ParticleQueryDecoder(
            hidden_channels, num_heads, num_queries, num_classes, particle_out_channels,
            num_layers=decoder_layers, dropout=dropout, pre_norm=pre_norm, use_compile=use_compile,
        )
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
        ##Latent tokens
        tokens = self.token_embed.unsqueeze(0).expand(batch_size, -1, -1).reshape(-1, self.hidden_channels)
        ##node positions in batch for sparse attention (n2t) -- query=token, kv=node
        node_local  = torch.arange(num_nodes, device=nodes.device).repeat_interleave(self.num_tokens)
        ##token positions in batch for sparse attention (n2t) -- query=token, kv=node
        token_local = (
            batch.unsqueeze(1) * self.num_tokens
            + torch.arange(self.num_tokens, device=nodes.device)
        ).reshape(-1)
        ##build node -> token edge index for sparse attention (n2t) -- query=token, kv=node 
        edge_index_node_token  = torch.stack([token_local, node_local], dim=0)   # query=token, kv=node
        token_layer_idx = 0 ##Handles the case where each layer has multiple token transformer invocations (weight-tied or not)
        for i in range(self.num_layers):
            ##n2t pass: each token attends to all nodes in its event (sparse attention)
            tokens = self.n2t_layers[i](tokens, nodes, edge_index_node_token)
            ##Grab the tokens
            tokens_seq = tokens.view(batch_size, self.num_tokens, -1)
            ##Handle t2t passes (weight-tied or not)
            for _ in range(self.token_layers_per_step[i]):
                if self.shared_token_transformer:
                    tokens_seq = self.token_transformer(tokens_seq)
                else:
                    tokens_seq = self.token_transformers[token_layer_idx](tokens_seq)
                    token_layer_idx += 1
            tokens = tokens_seq.reshape(-1, self.hidden_channels)
            
            if i < self.num_layers - 1 or self.final_t2n:
                # dense gather: every node attends all of its event's tokens
                nodes = self.t2n_layers[i](nodes, tokens_seq, batch)

        token_out = tokens.view(batch_size, self.num_tokens, -1)

        # Diagnostic only -- plain instance attributes, not buffers/parameters, so they
        # never touch state_dict() and a checkpoint trained with this present loads
        # identically to one without it. Pulled by the engine for wandb logging when
        # present (hasattr-gated there); the base model's weights are unaffected either
        # way, and forward() behaves the same whether or not anything reads these after.
        with torch.no_grad():
            token_norm = F.normalize(token_out, p=2, dim=-1)
            sim = torch.bmm(token_norm, token_norm.transpose(1, 2)).mean(dim=0)
            sim.fill_diagonal_(0)
            self.token_sim        = sim.sum(dim=-1) / (self.num_tokens - 1)
            self.token_sim_matrix = sim

        ##Particle decoder on the enriched hits
        return self.particle_decoder(nodes, batch, batch_size)

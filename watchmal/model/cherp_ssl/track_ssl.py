"""
CheRP SSL with tracks: hit reconstruction where every prediction is made from a few Cherenkov tracks. No truth anywhere: the
tracks are learned only because the hits can't be predicted without them. Engine watchmal/engine/graph/pretrain_hit_recon.py,
loss watchmal/loss/hit_recon.py; masked views (PatchReconViews) or the whole event (FullReconViews), ssl_views.py.

Tokens per view: [registers | track tokens]. Registers: token blocks only. Each track token carries a track (track_light.py,
9 raw numbers: direction, vertex, t0, light and type dials), read off it by a head after the plain layers
(theta = init_head(token)) and corrected after every Cherenkov layer (theta += step_head(token), starting at no change).

Encoder (num_layers, of them the first num_plain_layers plain):
- plain layer: the track tokens read the visible hits (standard attention, layers.AttentionLayer), the token blocks, then the
  visible hits read the track tokens (layers.DenseTokenAttentionLayer). The query rows are left as encoded.
- Cherenkov layer: the tracks read the visible hits through their frame (track_layers.TrackReadLayer), the token blocks, the
  tracks are corrected, the frame is recomputed, and the visible hits read the tracks through it (TrackWriteLayer; not after
  the last layer, where nothing reads them).
The two models differ only in how the query rows (masked hits and unhit PMTs: position and the mask flag) are decoded:
- CheRPTrackSSL: each query row reads the track tokens through the frame in every Cherenkov layer (the 2026-12-21
  track_dials_end model). The tokens have read the visible hits, so only masking keeps the answer from the query rows.
- CheRPTrackBottleneckSSL: the query rows read nothing from the encoder but the final tracks' numbers: each track's final
  theta becomes a token (an MLP of direction, vertex, t0, ln N, type, length, delayed or not), read through the final frame
  readout_layers times (the 2026-12-21 track_bottleneck model). Light can only be explained by a track's numbers, so it
  also trains with nothing masked (the track autoencoder, FullReconViews).
Both: the hit head (heads.TrackLightHead) reads the query rows' states with the final tracks' light.

Rings start blurred by blur_deg[0], shrinking to blur_deg[1] over blur_steps training steps; the delayed tracks' arrival
peaks start widened by delayed_blur_ns, shrinking to 0 over the same steps.

Overlap penalty (self.penalty after each forward, overlap_weight x its mean over the views; the engine adds its gradient, not
its value): for each pair of tracks, the cosine between their direct light over the view's query PMTs, above OVERLAP_FREE,
x exp(-(start time difference / OVERLAP_NS)^2 / 2) x the weaker track's share of the view's light. Only the weaker track
gets its gradient: it dims, moves or changes time. A cost, not a ban.

For speed: the visible hits and the query rows are in blocks of their own; the frame takes each block's tracks once; the frame
and the Cherenkov layers are compiled (the methods, so the state dict keeps its names); the plain layers, the token blocks and
the writes run in bf16, the frame, the Cherenkov reads and the hit head in fp32. 4,000-step tests (2026-12-21/22,
CheRP/cherp_profiling/short_train_tracks.py): 1 plain + 3 Cherenkov layers learn as well as all-Cherenkov track_dials at a
quarter of the time; 3 + 2 learns worse.

After each forward (no gradient, not in the state dict): self.last_theta (Cherenkov layers + 1, views, tracks, 9), the raw
tracks after the plain layers and after each Cherenkov layer; track_light.physical gives their physical values and
light_shares each track's share of the light at any PMT. With no query rows (the probes show every hit) the forward returns
no columns.
"""
import math
from typing import NamedTuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from watchmal.model.cherp_ssl.heads import NUM_COLUMNS, TrackLightHead
from watchmal.model.cherp_ssl.layers import (
    AttentionLayer, DenseTokenAttentionLayer, TokenTransformerBlock, _zero_linear, block_layout, make_norm,
    position_fourier, time_fourier,
)
from watchmal.model.cherp_ssl.track_layers import TrackReadLayer, TrackWriteLayer
from watchmal.model.cherp_ssl.track_light import LENGTH_SCALE_CM, NUM_TRACK, TrackDials

OVERLAP_FREE = 0.5
OVERLAP_NS = 50.0
NUM_THETA_INPUTS = 11      # CheRPTrackBottleneckSSL.theta_inputs


def bf16():
    return torch.autocast('cuda', dtype=torch.bfloat16)


class Rows(NamedTuple):
    """Some of the views' rows (the visible hits, or the queries) in blocks of block_size rows of one view."""
    slot: torch.Tensor          # (N,) each row's place in blocks * block_size
    block_event: torch.Tensor   # (blocks,)
    valid: torch.Tensor         # (blocks, block_size), False on the padding
    pos: torch.Tensor           # (blocks, block_size, 3) cm
    time: torch.Tensor          # (blocks, block_size) ns, 0 on the queries


class _TrackSSL(nn.Module):
    """The encoder and everything else the two models share. A model adds its query decoding: query_layer (in every
    Cherenkov layer) and query_readout (after the last), and calls finish_init."""
    def __init__(
        self,
        in_channels,
        hidden_channels,
        num_track_writes,                ##TrackWriteLayers in t2n_layers after the plain ones
        block_size=64, ##hits per block of the blocked layout
        num_layers=4, ##the first num_plain_layers plain, the rest through the tracks
        num_plain_layers=1,
        num_heads=8,
        num_tracks=6, ##track tokens: one track each
        num_delayed=2, ##of them, the last ones: delayed tracks
        num_registers=12, ##token blocks only
        token_layers_per_step=4,
        pos_fourier_bands=11,
        pos_cols=(2, 3, 4),
        time_fourier_bands=11,
        time_col=0,
        charge_col=1,
        norm_type='dyt',
        frame_hidden=32, ##width of the learned bias MLPs
        hit_pos_norm=(-3300.0, 3300.0), ##[min, max] of the Normalize, cm
        hit_time_norm=(550.0, 1900.0), ##[min, max] of the Normalize, ns
        blur_deg=(15.0, 0.0), ##the rings' extra blur at the start and from blur_steps on
        blur_steps=10000, ##training steps
        delayed_blur_ns=100.0, ##extra width of the delayed tracks' arrival peaks at the start, 0 from blur_steps on
        overlap_weight=0.1, ##of the overlap penalty (self.penalty)
        use_compile=True,
        head=None, ##TrackLightHead's settings
    ):
        super().__init__()
        if not 1 <= num_plain_layers < num_layers:
            raise ValueError("num_plain_layers must be at least 1 and leave at least one Cherenkov layer")
        self.hidden_channels       = hidden_channels
        self.block_size            = block_size
        self.num_layers            = num_layers
        self.num_plain_layers      = num_plain_layers
        self.num_tracks            = num_tracks
        self.pos_fourier_bands     = pos_fourier_bands
        self.pos_cols              = list(pos_cols)
        self.time_fourier_bands    = time_fourier_bands
        self.time_col              = time_col
        self.charge_col            = charge_col
        self.hit_pos_norm          = tuple(float(v) for v in hit_pos_norm)
        self.hit_time_norm         = tuple(float(v) for v in hit_time_norm)
        self.blur_range            = tuple(math.radians(float(v)) for v in blur_deg)
        self.blur_steps            = int(blur_steps)
        self.delayed_blur_ns       = float(delayed_blur_ns)
        self.overlap_weight        = float(overlap_weight)
        self.use_compile           = use_compile
        self.register_buffer('step', torch.zeros((), dtype=torch.long))   # training forwards so far, for the blur
        self.token_layers_per_step = int(token_layers_per_step)
        self.num_special_tokens    = num_registers   # every token before the track tokens
        self.total_tokens          = self.num_special_tokens + num_tracks
        self.track_slice           = slice(self.num_special_tokens, self.total_tokens)

        token_init = torch.empty(self.total_tokens, hidden_channels)
        nn.init.orthogonal_(token_init)
        self.token_init = nn.Parameter(token_init.reshape(-1))   # learned; 1-D, so no weight decay

        self.encoder = nn.Sequential(
                nn.Linear(in_channels + 6 * pos_fourier_bands + 2 * time_fourier_bands + 1, hidden_channels),
                nn.GELU(),
                make_norm(norm_type, hidden_channels),
                nn.Linear(hidden_channels, hidden_channels))
        num_track_layers = num_layers - num_plain_layers
        self.n2t_layers = nn.ModuleList([
            AttentionLayer(hidden_channels, num_heads, 0.0, pre_norm=True, use_compile=use_compile, norm_type=norm_type,
                           count_feature=True)
            for _ in range(num_plain_layers)
        ])
        self.ring_layers = nn.ModuleList([
            TrackReadLayer(hidden_channels, num_heads, frame_hidden=frame_hidden, norm_type=norm_type)
            for _ in range(num_track_layers)
        ])
        self.t2n_layers = nn.ModuleList(
            [DenseTokenAttentionLayer(hidden_channels, num_heads, 0.0, pre_norm=True, use_compile=use_compile,
                                      norm_type=norm_type) for _ in range(num_plain_layers)]
            + [TrackWriteLayer(hidden_channels, num_heads, frame_hidden=frame_hidden, norm_type=norm_type)
               for _ in range(num_track_writes)])
        self.token_transformers = nn.ModuleList([
            TokenTransformerBlock(hidden_channels, num_heads, 0.0, pre_norm=True, norm_type=norm_type)
            for _ in range(num_layers * self.token_layers_per_step)
        ])

        def theta_head(last):
            return nn.Sequential(make_norm(norm_type, hidden_channels), nn.Linear(hidden_channels, hidden_channels),
                                 nn.GELU(), last)
        self.theta_init_head  = theta_head(nn.Linear(hidden_channels, NUM_TRACK))
        self.theta_step_heads = nn.ModuleList([theta_head(_zero_linear(hidden_channels, NUM_TRACK))   # starts at no change
                                               for _ in range(num_track_layers)])
        self.track_light = TrackDials(num_delayed)
        self.register_buffer('is_delayed', (torch.arange(num_tracks) >= num_tracks - num_delayed).float(), persistent=False)
        self.hit_head = TrackLightHead(hidden_channels, time_norm=self.hit_time_norm, **(head or {}))

    def finish_init(self, *more_layers):
        """Compile the frame and the Cherenkov layers (more_layers: the model's own), if use_compile."""
        if self.use_compile:     ##the methods, not the modules: the state dict keeps its names
            ##every layer object x training / eval needs its own compiled copy; torch's default of 8 per function runs out
            torch._dynamo.config.cache_size_limit = max(torch._dynamo.config.cache_size_limit, 64)
            self.frame = torch.compile(self.frame)
            for layer in [*self.ring_layers, *self.t2n_layers[self.num_plain_layers:], *more_layers]:
                layer.forward = torch.compile(layer.forward)

    @property
    def token_embed(self):
        """(total_tokens, hidden): the learned start of every token, [registers | track tokens]."""
        return self.token_init.view(self.total_tokens, self.hidden_channels)

    def blur(self):
        """The rings' extra blur now (radians): from blur_range[0] straight to blur_range[1] over blur_steps."""
        return self.blur_range[0] + (self.blur_range[1] - self.blur_range[0]) * self.progress()

    def progress(self):
        """0 at the first training step, 1 from blur_steps on."""
        return (self.step.float() / max(self.blur_steps, 1)).clamp(0.0, 1.0)

    def rows(self, x, batch, batch_size, visible):
        """x (N, in_channels) rows of the views, all visible hits or all queries, batch (N,) their view, sorted -> Rows."""
        slot, block_event, valid = block_layout(batch, batch_size, self.block_size)
        (p_lo, p_hi), (t_lo, t_hi) = self.hit_pos_norm, self.hit_time_norm
        pos = self.to_blocks(p_lo + (p_hi - p_lo) * x[:, self.pos_cols].float(), slot, valid)
        time = pos.new_zeros(valid.numel())
        if visible:
            time = time.index_copy(0, slot, t_lo + (t_hi - t_lo) * x[:, self.time_col].float())
        return Rows(slot, block_event, valid, pos.view(*valid.shape, 3), time.view(valid.shape))

    @staticmethod
    def to_blocks(x, slot, valid):
        """(N, F) -> (blocks * block_size, F), 0 on the padding."""
        return x.new_zeros((valid.numel(), x.size(1))).index_copy(0, slot, x)

    def frame(self, pos, time, visible, block_event, settings):
        """Rows in blocks (pos (blocks, rows, 3) cm, time (blocks, rows) ns, visible (blocks, rows) bool) seen from the tracks,
        settings (B, S, 13). Returns, one row after the other, track_light's log_direct, log_indirect, arrival and log_ring
        (rows, S); the attention's features (rows, S, NUM_PAIR); log_share (rows, S), each track's share of the light expected
        there, the dark floor included; and seen (B, S), the log of the light each track expects at the visible rows."""
        light = self.track_light(pos, block_event, settings)
        log_light = torch.logaddexp(light['log_direct'], light['log_indirect'])
        dark = self.hit_head.log_mu_dark.expand(log_light.shape[:-1]).unsqueeze(-1)
        log_share = log_light - torch.logsumexp(torch.cat([log_light, dark], dim=-1), dim=-1, keepdim=True)
        late = torch.where(visible.unsqueeze(-1), time.unsqueeze(-1) - light['arrival'], torch.zeros_like(log_light))
        features = torch.cat([light['geometry'], torch.stack([
            torch.tanh(late / 2.0), torch.tanh(late / 10.0), 0.25 * torch.asinh(late / 25.0), torch.exp(log_share),
            torch.tanh(log_light / 4.0)], dim=-1)], dim=-1)
        expected = (torch.exp(log_light.clamp_max(8.0)) * visible.unsqueeze(-1)).sum(1)                 # (blocks, S)
        seen = torch.log(expected.new_zeros(settings.shape[:2]).index_add(0, block_event, expected) + 1e-6)
        return tuple(t.flatten(0, 1) for t in (light['log_direct'], light['log_indirect'], light['arrival'], light['log_ring'],
                                               features, log_share)) + (seen,)

    def overlap(self, log_direct, valid, block_event, theta):
        """The mean over the views of the overlap penalty (module docstring), not weighted. log_direct (rows, S) of the
        queries, valid (blocks, block_size)."""
        B, S, _ = theta.shape
        light = (torch.exp(log_direct.clamp(-20.0, 8.0)) * valid.reshape(-1, 1)).view(*valid.shape, S)
        size = torch.sqrt(light.new_zeros(B, S).index_add(0, block_event, (light ** 2).sum(1)) + 1e-12)
        u = light / size[block_event].unsqueeze(1)
        cosine = u.new_zeros(B, S, S).index_add(0, block_event, torch.matmul(u.transpose(1, 2), u.detach()))    # gradient to the first
        _, _, t0, ln_n, _ = self.track_light.physical(theta)
        n = torch.exp(ln_n)
        share = n / n.sum(1, keepdim=True).detach()
        together = torch.exp(-0.5 * ((t0.unsqueeze(2) - t0.detach().unsqueeze(1)) / OVERLAP_NS) ** 2)
        order = torch.arange(S, device=n.device)
        weaker = (n.unsqueeze(2) < n.unsqueeze(1)) | ((n.unsqueeze(2) == n.unsqueeze(1)) & (order[:, None] > order[None, :]))
        return (weaker * F.relu(cosine - OVERLAP_FREE) * together * share.unsqueeze(2)).sum((1, 2)).mean()

    def encode(self, x, masked):
        """On query rows time, charge and the time Fourier features are 0 and the flag 1."""
        flag = masked.to(x.dtype).unsqueeze(1)
        x = x.clone()
        x[:, self.time_col]   = x[:, self.time_col] * (1.0 - flag[:, 0])
        x[:, self.charge_col] = x[:, self.charge_col] * (1.0 - flag[:, 0])
        fourier = position_fourier(x, self.pos_cols, self.pos_fourier_bands)
        t_fourier = time_fourier(x, self.time_col, self.time_fourier_bands) * (1.0 - flag)
        return self.encoder(torch.cat([x, fourier, t_fourier, flag], dim=1))

    def token_blocks(self, tokens_seq, layer):
        with bf16():
            for j in range(self.token_layers_per_step):
                tokens_seq = self.token_transformers[layer * self.token_layers_per_step + j](tokens_seq)
        return tokens_seq.float()

    def write(self, layer, states, *args):
        """Rows' states after reading the tracks in t2n_layers[layer]."""
        with bf16():
            return self.t2n_layers[layer](states, *args).float()

    def query_layer(self, i, tracks, theta, queries, ask, look):
        """In Cherenkov layer i: the query rows' states, and the frame at them (look's output) or None."""
        raise NotImplementedError

    def query_readout(self, theta, queries, ask, look, ask_frame):
        """After the last Cherenkov layer, with the final tracks: the query rows' states and the frame at them."""
        raise NotImplementedError

    def forward(self, x, batch, batch_size, masked, target, censored):
        """x (N, in_channels) every row of the views, sorted by view; masked (N,) bool, the query rows; target (Q, 2),
        censored (Q,) in the order of x[masked]. Returns the head's columns there."""
        B, C = batch_size, self.hidden_channels
        blur = self.blur()
        time_blur = self.delayed_blur_ns * (1.0 - self.progress()) * self.is_delayed
        if self.training:
            self.step += 1
        nodes = self.encode(x, masked)
        shown = ~masked
        hits = self.rows(x[shown], batch[shown], B, visible=True)
        ask  = self.rows(x[masked], batch[masked], B, visible=False)
        states, queries = self.to_blocks(nodes[shown], hits.slot, hits.valid), self.to_blocks(nodes[masked], ask.slot, ask.valid)

        def look(rows, theta):
            return self.frame(rows.pos, rows.time, rows.valid & (rows is hits), rows.block_event, self.track_light.settings(theta, blur))

        tokens_seq = self.token_embed.unsqueeze(0).expand(B, -1, -1)
        for i in range(self.num_plain_layers):      ##the track tokens read the visible hits and are read by them, standard attention
            with bf16():
                tokens = self.n2t_layers[i](tokens_seq.reshape(B * self.total_tokens, C), states, hits.valid, hits.block_event, B,
                                            self.num_special_tokens)
            tokens_seq = self.token_blocks(tokens.view(B, self.total_tokens, C), i)
            tracks = tokens_seq[:, self.track_slice]
            states = self.write(i, states, tracks, hits.valid, hits.block_event)
        theta = self.theta_init_head(tracks).float()
        thetas = [theta]

        ask_frame = None
        for k in range(self.num_layers - self.num_plain_layers):
            i = self.num_plain_layers + k
            ##every track reads all the visible hits, the ones on its own ring most
            if k == 0:
                _, _, _, log_ring, features, _, seen = look(hits, theta)
            own = torch.stack([*self.track_light.dials(theta), seen], dim=-1)
            tracks = self.ring_layers[k](tokens_seq[:, self.track_slice], states, features, log_ring, hits.valid, hits.block_event, own)
            tokens_seq = self.token_blocks(torch.cat([tokens_seq[:, :self.num_special_tokens], tracks], dim=1), i)
            tracks = tokens_seq[:, self.track_slice]
            theta = theta + self.theta_step_heads[k](tracks).float()
            thetas.append(theta)
            if i < self.num_layers - 1:             ##the visible hits, for the next read
                _, _, _, log_ring, features, log_share, seen = look(hits, theta)
                states = self.write(i, states, tracks, features, log_share, hits.valid, hits.block_event)
            queries, ask_frame = self.query_layer(i, tracks, theta, queries, ask, look)

        self.last_theta = torch.stack(thetas).detach()          # for the probes: the first tracks, then after each Cherenkov layer
        if not ask.valid.size(0):                               # the probes show every hit and ask nothing
            self.penalty = theta.new_zeros(())
            return theta.new_zeros((0, NUM_COLUMNS))
        queries, ask_frame = self.query_readout(theta, queries, ask, look, ask_frame)
        log_direct, log_indirect, arrival = ask_frame[:3]
        self.penalty = self.overlap_weight * self.overlap(log_direct, ask.valid, ask.block_event, theta)
        light = dict(log_direct=log_direct[ask.slot], log_indirect=log_indirect[ask.slot], arrival=arrival[ask.slot], time_blur=time_blur)
        return self.hit_head(queries[ask.slot], light, target, censored)

    @torch.no_grad()
    def light_shares(self, theta, pos, event):
        """(N, S): each track's share of the light expected at PMTs pos (cm) of events event, for raw tracks theta (B, S, 9);
        the rest, 1 - the sum, is the dark floor's."""
        light = self.track_light(pos.float().unsqueeze(1), event, self.track_light.settings(theta, self.blur()))    # blocks of one row
        mu = (torch.exp(light['log_direct']) + torch.exp(light['log_indirect'])).squeeze(1)
        return mu / (mu.sum(1, keepdim=True) + torch.exp(self.hit_head.log_mu_dark))


class CheRPTrackSSL(_TrackSSL):
    """The query rows read the track tokens through the frame in every Cherenkov layer (module docstring). Masked views only:
    with nothing masked the tokens would hand the query rows their answer."""
    def __init__(self, in_channels, hidden_channels, num_layers=4, num_plain_layers=1, **settings):
        super().__init__(in_channels, hidden_channels, num_layers - num_plain_layers, num_layers=num_layers,
                         num_plain_layers=num_plain_layers, **settings)
        self.finish_init()

    def query_layer(self, i, tracks, theta, queries, ask, look):
        if not ask.valid.size(0):
            return queries, None
        ask_frame = look(ask, theta)
        return self.write(i, queries, tracks, ask_frame[4], ask_frame[5], ask.valid, ask.block_event), ask_frame

    def query_readout(self, theta, queries, ask, look, ask_frame):
        return queries, ask_frame


class CheRPTrackBottleneckSSL(_TrackSSL):
    """The query rows read only tokens made from the final tracks' numbers (module docstring). Masked or whole-event views."""
    def __init__(self, in_channels, hidden_channels, num_layers=4, num_plain_layers=1, readout_layers=2, norm_type='dyt',
                 frame_hidden=32, num_heads=8, **settings):
        super().__init__(in_channels, hidden_channels, num_layers - num_plain_layers - 1, num_layers=num_layers,
                         num_plain_layers=num_plain_layers, norm_type=norm_type, frame_hidden=frame_hidden,
                         num_heads=num_heads, **settings)
        self.theta_token = nn.Sequential(nn.Linear(NUM_THETA_INPUTS, hidden_channels), nn.GELU(),
                                         make_norm(norm_type, hidden_channels), nn.Linear(hidden_channels, hidden_channels))
        self.readout_layers = nn.ModuleList([TrackWriteLayer(hidden_channels, num_heads, frame_hidden=frame_hidden,
                                                             norm_type=norm_type) for _ in range(readout_layers)])
        self.finish_init(*self.readout_layers)

    def theta_inputs(self, theta):
        """(B, S, NUM_THETA_INPUTS): a track's own numbers and nothing else, each about unit size: direction, vertex / tank,
        (t0 - middle of the time window) / its half width, (ln N - 11) / 2, type, asinh(length / LENGTH_SCALE_CM), delayed."""
        d, v, t0, ln_n, length = self.track_light.physical(theta)
        _, kind = self.track_light.dials(theta)
        (_, p_hi), (t_lo, t_hi) = self.hit_pos_norm, self.hit_time_norm
        delayed = self.is_delayed.expand(theta.shape[:2])
        return torch.cat([d, v / p_hi, torch.stack([(t0 - (t_lo + t_hi) / 2.0) / ((t_hi - t_lo) / 2.0), (ln_n - 11.0) / 2.0,
                                                    kind, torch.asinh(length / LENGTH_SCALE_CM), delayed], dim=-1)], dim=-1)

    def query_layer(self, i, tracks, theta, queries, ask, look):
        return queries, None

    def query_readout(self, theta, queries, ask, look, ask_frame):
        ask_frame = look(ask, theta)
        own_tokens = self.theta_token(self.theta_inputs(theta))
        for layer in self.readout_layers:
            with bf16():
                queries = layer(queries, own_tokens, ask_frame[4], ask_frame[5], ask.valid, ask.block_event).float()
        return queries, ask_frame

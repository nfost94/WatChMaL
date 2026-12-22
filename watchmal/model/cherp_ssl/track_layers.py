"""
Cherenkov attention of the CheRP SSL track models (track_ssl.py): attention through the tracks' frame, both ways. From the
track_dials (2026-12-19) and slot_track models.

For each row (a PMT) and track the model builds pair features (track_ssl.py frame): where the PMT sits in the track's frame
(TrackDials' geometry), how late the hit is on the track (0 on a query row, whose time is never used), the track's share of
the light expected there, and that light. Both layers put physics inside the softmax as a fixed log bias plus a bounded
learned one (BIAS_MAX tanh of an MLP of the pair features, starting at 0), and average the pair features alongside the
values:
- TrackReadLayer (n2t): each track reads its event's visible hits; fixed bias log(ring + RING_FLOOR), ring the sharp edge of
  its own ring at the hit. It also sees its own light: ln N, the type, the light it expects at the visible hits (seen), and
  per head the logsumexp of its scores less seen (excess, on a fine scale: above, the track is too dim).
- TrackWriteLayer (t2n): each row reads its event's tracks; fixed bias log(share + SHARE_FLOOR). So a row knows which track
  explains it, and how late it is on that one.
pre_norm, residual. Softmax over an event's hits in pieces (blocks), as layers.CompiledLayerCore.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from watchmal.model.cherp_ssl.layers import _zero_linear, make_norm, to_heads

RING_FLOOR = 0.1                  # a hit off the ring keeps ~1/10 of the weight of one on it
SHARE_FLOOR = 0.1                 # a track explaining none of a hit's light keeps ~1/10 of the weight of one explaining it all
BIAS_MAX = 2.0                    # the learned part of the attention bias
LSE_GAIN = 5.0                    # a 2% difference in light moves TrackReadLayer's comparison by 0.1
NUM_FEATURES = 12                 # the geometry (9) and lateness (3) of a (row, track) pair
NUM_PAIR = NUM_FEATURES + 2       # with the track's share of the light and that light: the pair features
NUM_OFFSETS = NUM_FEATURES + 6    # track_offsets


def track_offsets(features):
    """features (..., 12) -> (..., NUM_OFFSETS), what a track averages over the hits it reads: the features, with cos(alpha) -
    cos(theta_c) times 10, and that offset and the 10 ns residual each times the unit vector off the track: which side the
    hits are off the cone or late on, i.e. which way to tilt or move the track."""
    cone, u, late = 10.0 * features[..., 5:6], features[..., 6:9], features[..., 10:11]
    return torch.cat([features[..., :5], cone, u, features[..., 9:12], cone * u, late * u], dim=-1)


class TrackReadLayer(nn.Module):
    """n2t: the tracks read the visible hits (module docstring)."""
    def __init__(self, hidden_channels, num_heads, frame_hidden=32, norm_type='layernorm'):
        super().__init__()
        assert hidden_channels % num_heads == 0
        self.num_heads = num_heads
        self.head_dim  = hidden_channels // num_heads
        self.scale     = math.sqrt(self.head_dim)
        self.q_proj = nn.Linear(hidden_channels, hidden_channels, bias=False)
        self.k_proj = nn.Linear(hidden_channels, hidden_channels, bias=False)
        self.v_proj = nn.Linear(hidden_channels, hidden_channels, bias=False)
        self.norm_q  = make_norm(norm_type, hidden_channels)
        self.norm_kv = make_norm(norm_type, hidden_channels)
        self.bias_mlp = nn.Sequential(nn.Linear(NUM_PAIR, frame_hidden), nn.GELU(), _zero_linear(frame_hidden, num_heads))
        self.mlp_l1 = nn.Linear(2 * hidden_channels + num_heads * (2 + NUM_OFFSETS) + 3, hidden_channels)
        self.mlp_l2 = nn.Linear(hidden_channels, hidden_channels)

    def scores(self, slots, kv_x, features, log_ring, key_valid, block_event):
        """(blocks, H, S, block_size): each track's score of each row, -inf on the rows that are no visible hit."""
        B, S, _ = slots.shape
        num_blocks, block_size = key_valid.shape
        Q = self.q_proj(self.norm_q(slots)).view(B, S, self.num_heads, self.head_dim)[block_event].permute(0, 2, 1, 3)
        K = to_heads(self.k_proj(self.norm_kv(kv_x)), num_blocks, self.num_heads, self.head_dim)
        bias = BIAS_MAX * torch.tanh(self.bias_mlp(features.to(kv_x.dtype)).float())        # (rows, S, H)
        bias = bias + torch.log(torch.exp(log_ring) + RING_FLOOR).unsqueeze(-1)
        scores = (torch.matmul(Q, K.transpose(-1, -2)) / self.scale).float()
        scores = scores + bias.view(num_blocks, block_size, S, self.num_heads).permute(0, 3, 2, 1)
        return scores.masked_fill(~key_valid[:, None, None, :], float('-inf'))

    def forward(self, slots, kv_x, features, log_ring, key_valid, block_event, own):
        """slots (B, S, C) the track tokens; kv_x (rows, C) the blocked row states, rows = blocks * block_size; features
        (rows, S, NUM_PAIR) and log_ring (rows, S) in each track's frame; key_valid (blocks, block_size) the visible hits;
        own (B, S, 3): ln N, type, log of the light seen. Returns the track tokens."""
        B, S, C = slots.shape
        H = self.num_heads
        num_blocks, block_size = key_valid.shape
        scores = self.scores(slots, kv_x, features, log_ring, key_valid, block_event)
        V = to_heads(self.v_proj(self.norm_kv(kv_x)), num_blocks, H, self.head_dim)

        ##softmax over the event's hits in pieces; an event without visible hits gets 0
        block_max = scores.detach().amax(dim=-1)
        event_max = torch.full((B, H, S), float('-inf'), device=scores.device, dtype=scores.dtype).scatter_reduce(
            0, block_event[:, None, None].expand_as(block_max), block_max, 'amax')
        has_hits = torch.isfinite(event_max)
        event_max = torch.where(has_hits, event_max, torch.zeros_like(event_max))
        weights = torch.exp(scores - event_max[block_event].unsqueeze(-1))                  # (blocks, H, S, block_size)

        def event_sum(x):
            return x.new_zeros((B,) + x.shape[1:]).index_add(0, block_event, x)

        total = event_sum(weights.sum(-1))                                                  # (B, H, S)
        norm = total.clamp_min(1e-30).unsqueeze(-1)
        agg = event_sum(torch.matmul(weights.to(V.dtype), V).float()) / norm                # (B, H, S, head_dim)
        offsets = track_offsets(features[..., :NUM_FEATURES]).view(num_blocks, block_size, S, NUM_OFFSETS).transpose(1, 2)
        mean_off = event_sum(torch.matmul(weights.transpose(1, 2), offsets)) / norm.transpose(1, 2)         # (B, S, H, ...)
        lse = torch.where(has_hits, event_max + torch.log(total.clamp_min(1e-30)), torch.zeros_like(total)).transpose(1, 2)
        ln_n, kind, seen = own.unbind(-1)
        excess = torch.where(has_hits.transpose(1, 2), torch.asinh(LSE_GAIN * (lse - seen.unsqueeze(-1))), torch.zeros_like(lse))
        light = torch.stack([(ln_n - 11.0) / 2.0, kind, seen / 5.0], dim=-1)

        combined = torch.cat([self.norm_q(slots), agg.transpose(1, 2).reshape(B, S, C), lse, excess, light,
                              mean_off.reshape(B, S, -1)], dim=-1)
        return slots + self.mlp_l2(F.gelu(self.mlp_l1(combined)))


class TrackWriteLayer(nn.Module):
    """t2n: the rows read their event's tracks (module docstring)."""
    def __init__(self, hidden_channels, num_heads, frame_hidden=32, norm_type='layernorm'):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim  = hidden_channels // num_heads
        self.scale     = math.sqrt(self.head_dim)
        self.q_proj = nn.Linear(hidden_channels, hidden_channels, bias=False)
        self.k_proj = nn.Linear(hidden_channels, hidden_channels, bias=False)
        self.v_proj = nn.Linear(hidden_channels, hidden_channels, bias=False)
        self.norm_q  = make_norm(norm_type, hidden_channels)
        self.norm_kv = make_norm(norm_type, hidden_channels)
        self.bias_mlp = nn.Sequential(nn.Linear(NUM_PAIR, frame_hidden), nn.GELU(), _zero_linear(frame_hidden, num_heads))
        self.mlp_l1 = nn.Linear(2 * hidden_channels + num_heads * NUM_PAIR, hidden_channels)
        self.mlp_l2 = nn.Linear(hidden_channels, hidden_channels)

    def token_heads(self, x, block_event):
        """(B, S, C) -> (blocks, H, S, head_dim)."""
        return x.view(x.size(0), -1, self.num_heads, self.head_dim)[block_event].transpose(1, 2)

    def scores(self, hits, slots, features, log_share, valid, block_event):
        """(blocks, H, block_size, S): each row's score of each track."""
        num_blocks, block_size = valid.shape
        Q = to_heads(self.q_proj(self.norm_q(hits)), num_blocks, self.num_heads, self.head_dim)
        K = self.token_heads(self.k_proj(self.norm_kv(slots)), block_event)
        bias = BIAS_MAX * torch.tanh(self.bias_mlp(features)) + torch.log(torch.exp(log_share) + SHARE_FLOOR).unsqueeze(-1)
        bias = bias.view(num_blocks, block_size, -1, self.num_heads).permute(0, 3, 1, 2)
        return torch.matmul(Q, K.transpose(-1, -2)) / self.scale + bias

    def forward(self, hits, slots, features, log_share, valid, block_event):
        """hits (rows, C) the blocked row states; slots (B, S, C) the track tokens; features (rows, S, NUM_PAIR), log_share
        (rows, S); valid (blocks, block_size) the real rows. Returns the rows; the padding is never updated."""
        num_blocks, block_size = valid.shape
        weights = torch.softmax(self.scores(hits, slots, features, log_share, valid, block_event), dim=-1)
        agg = torch.matmul(weights, self.token_heads(self.v_proj(self.norm_kv(slots)), block_event)).transpose(1, 2)
        place = torch.matmul(weights.transpose(1, 2), features.view(num_blocks, block_size, -1, NUM_PAIR))  # (blocks, rows, H, F)
        combined = torch.cat([self.norm_q(hits), agg.flatten(2).flatten(0, 1), place.flatten(2).flatten(0, 1)], dim=-1)
        return hits + self.mlp_l2(F.gelu(self.mlp_l1(combined))) * valid.view(-1, 1)

"""
Pure-PyTorch sparse 3D convolution on voxelised PMT hits (no spconv), for use inside the graph models.

Hits are voxelised per event on a regular grid over the (min-max normalised) PMT positions, so the
rotation / flip augmentations are handled like any other positions. Each level of the hierarchy holds
the active voxels of every event in the batch. As in spconv, each level builds a rulebook once: for every
kernel offset, the (input row, output row) pairs whose neighbour actually exists, so the convs only gather
and multiply real pairs (on the PMT surface, at ~20% occupancy, a voxel has a few of its 26 neighbours).
Neighbour look-ups go through a dense per-event table of the grid. Everything is gather / scatter / matmul,
so the model exports to ONNX.

Conventions follow spconv's SubMConv3d / SparseConv3d(k=2, s=2) / SparseInverseConv3d, i.e. the
equivalent dense torch ops evaluated on the active sites (zero input elsewhere):
  SubMConv3d   : out_i     = sum_k W_k x_{i+d_k}, d_k in {-1,0,1}^3, output on active sites only
  DownConv3d   : out_p     = sum_o W_o x_{2p+o},  o in {0,1}^3        (conv3d, kernel 2, stride 2)
  UpConv3d     : out_{2p+o} = W_o x_p                                  (conv_transpose3d, kernel 2, stride 2)

SubMConv3d can take some input channels relative to the centre voxel, sum_k W_k (x_j - x_i): with the
time channel this makes the conv exactly invariant to a constant time shift of the event, for any
occupancy (the zero-sum weight trick of ResNet's ShiftInvariantConv2d is only exact on full windows).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import List, Sequence, Tuple

import torch
import torch.nn as nn


# 27 neighbour offsets of a 3x3x3 kernel, k = (dx+1)*9 + (dy+1)*3 + (dz+1); offset 13 is the centre
_SUBM_OFFSETS = torch.tensor([[dx, dy, dz] for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1)],
                             dtype=torch.long)
_CENTRE = 13

# per kernel offset: (offset index, input rows, output rows)
Rules = List[Tuple[int, torch.Tensor, torch.Tensor]]


def _linear_key(coords: torch.Tensor, batch: torch.Tensor, grid: int) -> torch.Tensor:
    # one integer per (event, voxel) in a batch_size * grid^3 key space
    return ((batch * grid + coords[..., 0]) * grid + coords[..., 1]) * grid + coords[..., 2]


def _group_by_offset(offset: torch.Tensor, rows_a: torch.Tensor, rows_b: torch.Tensor, num_offsets: int) -> Rules:
    # split the pairs (rows_a, rows_b) by kernel offset; one host sync for the group sizes
    order = torch.argsort(offset, stable=True)
    offset, rows_a, rows_b = offset[order], rows_a[order], rows_b[order]
    counts = torch.bincount(offset, minlength=num_offsets).tolist()
    rules, start = [], 0
    for k, n in enumerate(counts):
        if n > 0:
            rules.append((k, rows_a[start:start + n], rows_b[start:start + n]))
        start += n
    return rules


@dataclass
class SparseLevel:
    """Active voxels of every event at one resolution."""
    coords: torch.Tensor                 # (M, 3) voxel indices (x, y, z) on a grid^3 lattice
    batch: torch.Tensor                  # (M,) event index
    grid: int
    batch_size: int
    subm_rules: Rules = field(default_factory=list)  # 3x3x3 neighbour pairs (in, out), centre excluded
    occupied: torch.Tensor = None        # (M, 27) which neighbours exist, centre included
    down_rules: Rules = field(default_factory=list)  # (child row, parent row) per offset o in {0,1}^3

    @property
    def num_voxels(self) -> int:
        return self.coords.size(0)

    @classmethod
    def from_keys(cls, keys: torch.Tensor, grid: int, batch_size: int) -> 'SparseLevel':
        z = keys % grid
        y = (keys // grid) % grid
        x = (keys // (grid * grid)) % grid
        b = keys // (grid * grid * grid)
        return cls(coords=torch.stack([x, y, z], dim=1), batch=b, grid=grid, batch_size=batch_size)

    def build_rules(self) -> None:
        # dense (event, voxel) -> row table; inactive neighbours read M
        M, G, device = self.num_voxels, self.grid, self.coords.device
        keys = _linear_key(self.coords, self.batch, G)
        lut = torch.full((self.batch_size * G ** 3,), M, dtype=torch.int32, device=device)
        lut[keys] = torch.arange(M, dtype=torch.int32, device=device)

        offsets = _SUBM_OFFSETS.to(device)
        inside = torch.ones(M, 27, dtype=torch.bool, device=device)
        for axis in range(3):
            c = self.coords[:, axis:axis + 1] + offsets[:, axis]
            inside &= (c >= 0) & (c < G)
        delta = (offsets[:, 0] * G + offsets[:, 1]) * G + offsets[:, 2]     # key shift of each offset
        nb_keys = torch.where(inside, keys.unsqueeze(1) + delta, keys.unsqueeze(1))
        rows = lut[nb_keys].long()
        self.occupied = inside & (rows < M)

        pairs = self.occupied.clone()
        pairs[:, _CENTRE] = False
        out_rows, k = pairs.nonzero(as_tuple=True)
        self.subm_rules = _group_by_offset(k, rows[out_rows, k], out_rows, 27)

    def coarsen(self) -> 'SparseLevel':
        # next level: voxels of twice the size; records each voxel's parent row and offset inside it
        G2 = (self.grid + 1) // 2
        keys, parent_row = torch.unique(_linear_key(self.coords // 2, self.batch, G2), return_inverse=True)
        o = self.coords % 2
        child_offset = (o[:, 0] * 2 + o[:, 1]) * 2 + o[:, 2]
        children = torch.arange(self.num_voxels, device=self.coords.device)
        self.down_rules = _group_by_offset(child_offset, children, parent_row, 8)
        return SparseLevel.from_keys(keys, G2, self.batch_size)


def _init_weight(*shape: int) -> nn.Parameter:
    # (kernel offsets, c_in, c_out), uniform +-1/sqrt(fan_in) as torch's conv default
    w = torch.empty(*shape)
    bound = 1.0 / math.sqrt(shape[0] * shape[1])
    nn.init.uniform_(w, -bound, bound)
    return nn.Parameter(w)


class SubMConv3d(nn.Module):
    """
    3x3x3 submanifold sparse conv. rel_channels: input channels taken relative to the centre voxel,
    sum_k W_k (x_j - x_i) over active neighbours j = (W * x)_i - x_i (W * occupancy)_i, which is exactly
    invariant to a constant added to those channels across the event.
    """
    def __init__(self, c_in: int, c_out: int, rel_channels: Sequence[int] = ()):
        super().__init__()
        self.weight = _init_weight(27, c_in, c_out)
        self.rel_channels = list(rel_channels)

    def forward(self, x: torch.Tensor, level: SparseLevel) -> torch.Tensor:
        out = x @ self.weight[_CENTRE]
        for k, rows_in, rows_out in level.subm_rules:
            # each output has at most one neighbour per offset, so rows_out has no repeats
            out.index_add_(0, rows_out, x[rows_in] @ self.weight[k])
        if self.rel_channels:
            occupied = level.occupied.to(x.dtype)
            for c in self.rel_channels:
                out = out - x[:, c:c + 1] * (occupied @ self.weight[:, c, :])
        return out


class DownConv3d(nn.Module):
    """Kernel 2 / stride 2 sparse conv from a level to the next coarser one."""
    def __init__(self, c_in: int, c_out: int):
        super().__init__()
        self.weight = _init_weight(8, c_in, c_out)

    def forward(self, x: torch.Tensor, fine: SparseLevel, coarse: SparseLevel) -> torch.Tensor:
        out = x.new_zeros(coarse.num_voxels, self.weight.size(2))
        for o, children, parents in fine.down_rules:
            out.index_add_(0, parents, x[children] @ self.weight[o])
        return out


class UpConv3d(nn.Module):
    """Inverse of DownConv3d: each fine voxel receives from its parent through its offset's weight."""
    def __init__(self, c_in: int, c_out: int):
        super().__init__()
        self.weight = _init_weight(8, c_in, c_out)

    def forward(self, x: torch.Tensor, fine: SparseLevel) -> torch.Tensor:
        out = x.new_zeros(fine.num_voxels, self.weight.size(2))
        for o, children, parents in fine.down_rules:
            out.index_add_(0, children, x[parents] @ self.weight[o])
        return out


class NormAct(nn.Module):
    def __init__(self, c: int):
        super().__init__()
        self.norm = nn.LayerNorm(c)
        self.act = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.norm(x))


class SubMBlock(nn.Module):
    def __init__(self, c_in: int, c_out: int, rel_channels: Sequence[int] = ()):
        super().__init__()
        self.c1 = SubMConv3d(c_in, c_out, rel_channels)
        self.n1 = NormAct(c_out)
        self.c2 = SubMConv3d(c_out, c_out)
        self.n2 = NormAct(c_out)

    def forward(self, x: torch.Tensor, level: SparseLevel) -> torch.Tensor:
        return self.n2(self.c2(self.n1(self.c1(x, level)), level))


class SparseUNet(nn.Module):
    """
    Same layout as watchmal/model/multiring/encoders/sparse_unet3D.SparseUNet3D (stem block, then per level
    a stride-2 down conv + block, then per level an inverse conv + skip concat + 1x1 fuse + block, then a
    1x1 projection), on SparseLevel hierarchies instead of spconv tensors.
    """
    def __init__(self, c_in: int, c_stem: int = 24, channels: Sequence[int] = (32, 48, 64),
                 rel_channels: Sequence[int] = ()):
        super().__init__()
        self.channels = list(channels)
        self.stem = SubMBlock(c_in, c_stem, rel_channels)

        self.downs, self.down_norms, self.blocks = nn.ModuleList(), nn.ModuleList(), nn.ModuleList()
        c_prev = c_stem
        for c in self.channels:
            self.downs.append(DownConv3d(c_prev, c))
            self.down_norms.append(NormAct(c))
            self.blocks.append(SubMBlock(c, c))
            c_prev = c

        self.ups, self.up_norms, self.fuses, self.upblocks = (nn.ModuleList() for _ in range(4))
        c_in_up = self.channels[-1]
        for d in range(len(self.channels) - 1, -1, -1):
            c_out = self.channels[d - 1] if d > 0 else c_stem
            self.ups.append(UpConv3d(c_in_up, c_out))
            self.up_norms.append(NormAct(c_out))
            self.fuses.append(nn.Linear(2 * c_out, c_out, bias=False))   # 1x1 conv on concat(up, skip)
            self.upblocks.append(SubMBlock(c_out, c_out))
            c_in_up = c_out

        self.out_proj = nn.Linear(c_in_up, c_stem, bias=False)

    @property
    def num_levels(self) -> int:
        return len(self.channels) + 1

    def forward(self, feats: torch.Tensor, levels: List[SparseLevel]) -> torch.Tensor:
        cur = self.stem(feats, levels[0])
        skips = [cur]
        for i, (down, norm, block) in enumerate(zip(self.downs, self.down_norms, self.blocks)):
            cur = block(norm(down(cur, levels[i], levels[i + 1])), levels[i + 1])
            skips.append(cur)

        for k, d in enumerate(range(len(self.channels) - 1, -1, -1)):
            up = self.up_norms[k](self.ups[k](cur, levels[d]))
            cur = self.upblocks[k](self.fuses[k](torch.cat([up, skips[d]], dim=1)), levels[d])

        return self.out_proj(cur)


class HitVoxelUNet(nn.Module):
    """
    Hits -> voxels -> SparseUNet -> back to hits.

    Voxelises each event's hits on a grid_size^3 lattice over positions min-max normalised to [0, 1]
    (data.x[:, pos_cols], e.g. Normalize with +-3300 cm: grid_size 66 = 100 cm voxels, the HK PMT pitch).
    Voxel input = [mean charge, number of hits, mean time] of its hits; the time channel is taken relative
    to the centre voxel in the first conv, so the conv features are invariant to a constant time shift.
    Absolute positions are not conv inputs: the lattice carries the geometry. Each hit gets its voxel's
    output feature, (N, c_stem).
    """
    def __init__(self, c_stem: int = 24, channels: Sequence[int] = (32, 48, 64), grid_size: int = 66,
                 time_col: int = 0, charge_col: int = 1, pos_cols: Sequence[int] = (2, 3, 4),
                 relative_time: bool = True):
        super().__init__()
        self.grid_size = grid_size
        self.time_col, self.charge_col = time_col, charge_col
        self.pos_cols = list(pos_cols)
        self.out_channels = c_stem
        self.unet = SparseUNet(3, c_stem, channels, rel_channels=[2] if relative_time else [])

    def forward(self, x: torch.Tensor, batch: torch.Tensor, batch_size: int) -> torch.Tensor:
        G = self.grid_size
        with torch.no_grad():
            coords = (x[:, self.pos_cols] * G).floor().long().clamp(0, G - 1)
            keys, hit_voxel = torch.unique(_linear_key(coords, batch, G), return_inverse=True)
            levels = [SparseLevel.from_keys(keys, G, batch_size)]
            for _ in range(self.unet.num_levels - 1):
                levels.append(levels[-1].coarsen())
            for level in levels:
                level.build_rules()

        M = levels[0].num_voxels
        hit_feats = torch.stack([x[:, self.charge_col], torch.ones_like(x[:, 0]), x[:, self.time_col]], dim=1)
        summed = x.new_zeros(M, 3).index_add(0, hit_voxel, hit_feats)
        n_hits = summed[:, 1:2]
        voxel_feats = torch.cat([summed[:, 0:1] / n_hits, n_hits, summed[:, 2:3] / n_hits], dim=1)

        return self.unet(voxel_feats, levels)[hit_voxel]

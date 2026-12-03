"""
Sparse-conv front end for CheRPConv: hits -> voxels -> spconv sparse U-Net -> back to hits.

Hits are voxelised per event on a regular grid over the (min-max normalised) PMT positions, so the
rotation / flip augmentations are handled like any other positions. Voxel input = [mean charge, number of
hits, mean time] of its hits. The first conv takes the time channel relative to the centre voxel,
sum_k W_k (t_j - t_i), so the conv features are exactly invariant to a constant time shift of the event for
any occupancy (the zero-sum weight trick of ResNet's ShiftInvariantConv2d is only exact on full windows).
Absolute positions are not conv inputs: the lattice carries the geometry.

The U-Net body is built from the blocks of watchmal/model/multiring/encoders/sparse_unet3D.py (SubMBlock,
Down, Up, BNAct1d), used unchanged. Compared with SparseUNet3D itself, the stem's first conv takes the time
channel relative to the centre voxel (exact time-shift invariance), the up-path blocks reuse the rulebook of
their level instead of building a new one, and the output stays one flat tensor (no per-event regrouping).
"""
from __future__ import annotations

import os
from typing import Sequence

os.environ.setdefault("SPCONV_ALGO", "native")   # as watchmal/dataset/multiring/voxelizer.py

import torch
import torch.nn as nn
import spconv.pytorch as spconv
from spconv.core import ConvAlgo
from spconv.pytorch import SparseConvTensor, SubMConv3d

from watchmal.model.multiring.encoders.sparse_unet3D import BNAct1d, SubMBlock, Down, Up


def _linear_key(coords: torch.Tensor, batch: torch.Tensor, grid: int) -> torch.Tensor:
    # one integer per (event, voxel) in a batch_size * grid^3 key space
    return ((batch * grid + coords[..., 0]) * grid + coords[..., 1]) * grid + coords[..., 2]


class RelativeSubMConv3d(nn.Module):
    """
    spconv SubMConv3d with some input channels taken relative to the centre voxel:
    sum_k W_k (x_j - x_i) over active neighbours = conv(x)_i - x_i * conv(e_c)_i, where e_c is 1 in channel c
    (the conv has no bias, so conv(e_c)_i = sum of W_k[c] over voxel i's active neighbours).
    """
    def __init__(self, c_in: int, c_out: int, rel_channels: Sequence[int], key: str):
        super().__init__()
        self.conv = SubMConv3d(c_in, c_out, 3, bias=False, indice_key=key, algo=ConvAlgo.Native)
        self.rel_channels = list(rel_channels)

    def forward(self, x: SparseConvTensor) -> SparseConvTensor:
        out = self.conv(x).features          # submanifold: same rows as x
        for c in self.rel_channels:
            e = torch.zeros_like(x.features)
            e[:, c] = 1.0
            out = out - x.features[:, c:c + 1] * self.conv(x.replace_feature(e)).features
        return x.replace_feature(out)


class _RelativeStem(nn.Module):
    """SubMBlock with a RelativeSubMConv3d as its first conv."""
    def __init__(self, c_in: int, c_out: int, rel_channels: Sequence[int], key: str):
        super().__init__()
        self.c1 = RelativeSubMConv3d(c_in, c_out, rel_channels, key)
        self.n1 = BNAct1d(c_out)
        self.c2 = SubMConv3d(c_out, c_out, 3, bias=False, indice_key=key, algo=ConvAlgo.Native)
        self.n2 = BNAct1d(c_out)

    def forward(self, x: SparseConvTensor) -> SparseConvTensor:
        y = self.c1(x)
        y = y.replace_feature(self.n1(y.features))
        y = self.c2(y)
        return y.replace_feature(self.n2(y.features))


class SpconvUNet(nn.Module):
    """SparseUNet3D's layout (stem, Down + SubMBlock per level, Up + SubMBlock per level, 1x1 out_proj)."""
    def __init__(self, c_in: int, c_stem: int = 24, channels: Sequence[int] = (32, 48, 64),
                 rel_channels: Sequence[int] = ()):
        super().__init__()
        self.channels = tuple(channels)
        level_key = lambda d: "subm1" if d == 0 else f"subm_down{d}"   # rulebook of level d

        self.stem = _RelativeStem(c_in, c_stem, rel_channels, key=level_key(0))
        self.downs, self.blocks = nn.ModuleList(), nn.ModuleList()
        c_prev = c_stem
        for i, c in enumerate(self.channels):
            self.downs.append(Down(c_prev, c, key=f"down{i+1}"))
            self.blocks.append(SubMBlock(c, c, key=level_key(i + 1)))
            c_prev = c

        self.ups, self.upblocks, self.up_skip_levels = nn.ModuleList(), nn.ModuleList(), []
        c_in_up = self.channels[-1]
        for d in range(len(self.channels) - 1, -1, -1):
            c_out = self.channels[d - 1] if d > 0 else c_stem
            self.ups.append(Up(c_in_up, c_out, c_out, key_down=f"down{d+1}", key_up=f"up{d+1}"))
            self.upblocks.append(SubMBlock(c_out, c_out, key=level_key(d)))
            self.up_skip_levels.append(d)
            c_in_up = c_out

        self.out_proj = SubMConv3d(c_in_up, c_stem, 1, bias=False, indice_key="subm1", algo=ConvAlgo.Native)

    def forward(self, x: SparseConvTensor) -> SparseConvTensor:
        cur = self.stem(x)
        levels = [cur]
        for down, block in zip(self.downs, self.blocks):
            cur = block(down(cur))
            levels.append(cur)
        for k, d in enumerate(self.up_skip_levels):
            cur = self.upblocks[k](self.ups[k](cur, levels[d]))
        return self.out_proj(cur)


class HitVoxelUNetSpconv(nn.Module):
    """
    (x, batch, batch_size) -> (N, c_stem): each hit gets its voxel's U-Net output feature. Positions are read
    from data.x[:, pos_cols], min-max normalised to [0, 1] (Normalize with +-3300 cm: grid_size 66 = 100 cm
    voxels, the HK PMT pitch).
    """
    def __init__(self, c_stem: int = 24, channels: Sequence[int] = (32, 48, 64), grid_size: int = 66,
                 time_col: int = 0, charge_col: int = 1, pos_cols: Sequence[int] = (2, 3, 4),
                 relative_time: bool = True):
        super().__init__()
        self.grid_size = grid_size
        self.time_col, self.charge_col = time_col, charge_col
        self.pos_cols = list(pos_cols)
        self.out_channels = c_stem
        self.unet = SpconvUNet(3, c_stem, channels, rel_channels=[2] if relative_time else [])
        # spconv's stride-2 conv (no padding) drops voxels whose 2-window runs past the canvas, so the canvas is
        # padded up to a multiple of 2^levels (66 -> 72 -> 36 -> 18 -> 9): every level halves exactly and the
        # edge voxels (PMTs near +3243 cm) survive; the extra empty space costs nothing in a sparse conv
        step = 2 ** len(channels)
        self.spatial_shape = [-(-grid_size // step) * step] * 3

    def forward(self, x: torch.Tensor, batch: torch.Tensor, batch_size: int) -> torch.Tensor:
        G = self.grid_size
        with torch.no_grad():
            coords = (x[:, self.pos_cols] * G).floor().long().clamp(0, G - 1)
            keys, hit_voxel = torch.unique(_linear_key(coords, batch, G), return_inverse=True)
            z, y, xx = keys % G, (keys // G) % G, (keys // (G * G)) % G
            b = keys // (G * G * G)
            indices = torch.stack([b, z, y, xx], dim=1).int()     # spconv order (batch, z, y, x)

        M = keys.numel()
        hit_feats = torch.stack([x[:, self.charge_col], torch.ones_like(x[:, 0]), x[:, self.time_col]], dim=1)
        summed = x.new_zeros(M, 3).index_add(0, hit_voxel, hit_feats)
        n_hits = summed[:, 1:2]
        voxel_feats = torch.cat([summed[:, 0:1] / n_hits, n_hits, summed[:, 2:3] / n_hits], dim=1)

        st = spconv.SparseConvTensor(voxel_feats, indices, self.spatial_shape, batch_size)
        return self.unet(st).features[hit_voxel]    # submanifold output: rows in the order of `indices`

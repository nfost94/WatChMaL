"""
PMTNeighbours: every pair of PMTs of a detector closer than a maximum radius, as a table built once from the geometry
file's positions (2026-12-10), for placing spherical patches around PMTs without distance matrices.

The table is CSR over the PMTs (rows of the geometry file): row p holds the PMTs within max_radius_cm of PMT p (p itself
included, at distance 0) in increasing distance, so the PMTs of a sphere of radius r <= max_radius_cm around p are the
first searchsorted(dist[row p], r) entries (distance < r). HK (19,746 PMTs, 600 cm): median 113 per PMT, at most 133,
2.26M pairs, ~18 MB.

patches(hit_pmt, k, ...) is PatchReconViews' patch rule (ssl_views.py): spheres of radius uniform in
[lo, hi) around random hits not yet in a patch, added until at least k hits are in the patches (the last can overshoot) or
max_patches. The hits are taken in one random order; a hit is a centre iff no earlier sphere covers its PMT, so each
centre is a uniform draw from the hits still visible, as in the one-at-a-time loop it replaces. The draws use torch's
generator (seeded per data worker).
"""
import numpy as np
import torch
from scipy.spatial import cKDTree


class PMTNeighbours:
    def __init__(self, pmt_pos, max_radius_cm):
        """pmt_pos (P, 3) cm, the geometry file's PMT positions in row order; max_radius_cm the largest patch radius."""
        pos = np.asarray(pmt_pos, dtype=np.float64)
        self.num_pmts = pos.shape[0]
        self.max_radius = float(max_radius_cm)
        pairs = cKDTree(pos).query_pairs(self.max_radius, output_type='ndarray')   # (pairs, 2), i < j, distance <= r
        row = np.concatenate([pairs[:, 0], pairs[:, 1], np.arange(self.num_pmts)])
        col = np.concatenate([pairs[:, 1], pairs[:, 0], np.arange(self.num_pmts)])
        dist = np.linalg.norm(pos[row] - pos[col], axis=1)
        order = np.lexsort((dist, row))                                                 # by PMT, then distance
        self.indices = col[order].astype(np.int64)
        self.dist = dist[order].astype(np.float32)
        self.indptr = np.concatenate([[0], np.cumsum(np.bincount(row, minlength=self.num_pmts))]).astype(np.int64)

    def patches(self, hit_pmt, k, lo, hi, max_patches):
        """
        hit_pmt (n,) long tensor, the PMT (geometry row) of each hit of the event, n >= 1; k the number of hits to cover;
        radii uniform in [lo, hi) cm, hi <= max_radius_cm. Returns (the masked hits (n,) bool tensor, the patch PMTs
        (num_pmts,) bool tensor): every hit on a patch PMT is masked.
        """
        assert hi <= self.max_radius, f"patch radius {hi} cm is beyond the table's {self.max_radius} cm"
        hit_pmt_np = hit_pmt.numpy()
        n = hit_pmt_np.size
        hits_on = np.bincount(hit_pmt_np, minlength=self.num_pmts)          # a PMT can be hit more than once
        order = torch.randperm(n).numpy()
        radius = (lo + (hi - lo) * torch.rand(n, dtype=torch.float64)).numpy()
        in_patch = np.zeros(self.num_pmts, dtype=bool)
        covered, kept = 0, 0
        indptr, indices, dist = self.indptr, self.indices, self.dist
        for i in order:
            c = hit_pmt_np[i]
            if in_patch[c]:                                                 # inside an earlier sphere: not a centre
                continue
            s, e = indptr[c], indptr[c + 1]
            nb = indices[s:s + np.searchsorted(dist[s:e], radius[i])]       # the PMTs at distance < radius
            new = nb[~in_patch[nb]]
            in_patch[new] = True
            covered += int(hits_on[new].sum())
            kept += 1
            if covered >= k or kept >= max_patches:
                break
        in_patch = torch.from_numpy(in_patch)
        return in_patch[hit_pmt], in_patch

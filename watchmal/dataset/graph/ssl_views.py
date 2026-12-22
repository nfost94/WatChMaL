"""
Views of the CheRP SSL training (watchmal/engine/graph/ssl.py), built per event in the data workers so the
GPU gets them ready and does no data-dependent selection. Randomness from torch's generator, which PyTorch seeds differently
in every worker.

The chain: AddUnhitPMTs (first) appends the event's unhit PMTs as rows; RandomCylindricalTransform (here) and Normalize
(pyg_transformations.py) act on hits and PMTs together; then one of
- PatchReconViews: masked views, patches of the event hidden, the hits there and some of the patches' unhit PMTs asked for;
- FullReconViews: the whole event, every hit shown and asked for, plus unhit PMTs from the whole detector (the track
  autoencoder; only for a model whose query rows read nothing but the tracks' numbers, track_ssl.CheRPTrackBottleneckSSL).

Both give the model and the engine, per row: x; view_id (long); masked (bool, the query rows: the rows of the hit term,
which the model must keep out of what it builds from the visible hits); query_hit (bool, the row is a hit); query_weight
(float: 1 on asked hits, the unhit weight on unhit queries, 0 on shown rows); recon_target (rows, 2), the normalised time
and charge of each hit row (0 on unhit queries), dequantised on the asked-for hits (_Dequantise); censored (bool, an
asked-for hit in the zero-charge cell). Rows are view by view; view_groups(data) numbers the views of a batch. A query row looks the same whether its PMT was hit or not
(position, time and charge 0, masked). data.pos, is_hit and pmt_id are removed, so the number of nodes is x's.
"""

import math

import numpy as np
import torch
from omegaconf import OmegaConf, ListConfig, DictConfig

from watchmal.dataset.graph.pmt_neighbours import PMTNeighbours


def _plain(v):
    return OmegaConf.to_container(v, resolve=True) if isinstance(v, (ListConfig, DictConfig)) else v


def _pmt_keys(pos):
    """One int64 per position on a 0.1 cm grid (|coordinate| < 52 m), for matching hit positions to PMT positions."""
    g = torch.round(pos.double() * 10.0).long() + (1 << 19)
    return (g[:, 0] << 40) | (g[:, 1] << 20) | g[:, 2]


class AddUnhitPMTs(torch.nn.Module):
    """
    First transform (before RandomCylindricalTransform and Normalize, so the added rows are rotated and normalised with the
    hits): appends one row per PMT of the detector (geometry_file, the dataset's) that has no hit in the event, at its
    position with time and charge 0. Adds per row:
    - is_hit (bool): the row is a hit (False on the added rows);
    - pmt_id (long): the row's PMT, its row in the geometry file (not named *index*, which PyG would shift when batching).
    Hits are matched to PMTs by their raw position (data.pos, rounded to 0.1 cm) against the geometry file's; a PMT hit
    more than once keeps one row per hit. data.pos gets the added PMTs' positions too.
    """
    def __init__(self, geometry_file, time_col=0, charge_col=1, pos_cols=(2, 3, 4)):
        super().__init__()
        self.time_col, self.charge_col, self.pos_cols = time_col, charge_col, list(_plain(pos_cols))
        self.pmt_pos = torch.from_numpy(np.asarray(np.load(geometry_file)["position"], dtype=np.float32))   # (P, 3) cm
        keys = _pmt_keys(self.pmt_pos)
        self.pmt_keys, self.pmt_order = torch.sort(keys)
        assert torch.unique(self.pmt_keys).numel() == keys.numel(), "PMT positions are not unique at 0.1 cm"

    def forward(self, data):
        keys = _pmt_keys(data.pos)
        where = torch.searchsorted(self.pmt_keys, keys).clamp(max=self.pmt_keys.numel() - 1)
        if not torch.equal(self.pmt_keys[where], keys):
            raise ValueError("AddUnhitPMTs: some hit positions (data.pos) are not PMT positions of the geometry file")
        hit_pmt = self.pmt_order[where]
        unhit = torch.ones(self.pmt_pos.size(0), dtype=torch.bool)
        unhit[hit_pmt] = False
        unhit = torch.nonzero(unhit).squeeze(1)

        rows = data.x.new_zeros((unhit.numel(), data.x.size(1)))
        rows[:, self.pos_cols] = self.pmt_pos[unhit].to(data.x.dtype)
        data.x = torch.cat([data.x, rows])
        data.pos = torch.cat([data.pos, self.pmt_pos[unhit].to(data.pos.dtype)])
        data.is_hit = torch.cat([torch.ones(hit_pmt.numel(), dtype=torch.bool), torch.zeros(unhit.numel(), dtype=torch.bool)])
        data.pmt_id = torch.cat([hit_pmt, unhit])
        return data


class RandomCylindricalTransform(torch.nn.Module):
    """
    A random rotation about z, then an upside-down flip (z -> -z) half the time, of the positions data.x[:, -3:]; nothing
    else. One draw per event, shared by all its views.
    """
    def forward(self, data):
        device = data.x.device
        theta = torch.rand(1, device=device) * 2 * torch.pi
        c, s = torch.cos(theta), torch.sin(theta)
        Rz = torch.tensor([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], device=device)
        if torch.rand(1, device=device) < 0.5:
            flip = torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, -1.0]], device=device)
        else:
            flip = torch.eye(3, device=device)
        R = flip @ Rz
        if data.x is not None and data.x.size(1) >= 3:
            data.x[:, -3:] = data.x[:, -3:] @ R.T
        return data


class _Noise:
    """Gaussian time noise (time_noise_ns) and multiplicative charge noise (charge_noise) on the shown hits, in Normalize's
    units: time linear, charge linear or log1p."""
    def __init__(self, feat_norm, apply_log, eps, time_col, charge_col, time_noise_ns, charge_noise):
        feat_norm, apply_log = _plain(feat_norm), _plain(apply_log)
        self.time_col, self.charge_col = time_col, charge_col
        self.charge_noise = charge_noise
        self.time_noise = time_noise_ns / (feat_norm[0][time_col] - feat_norm[1][time_col])
        self.charge_log = bool(apply_log[charge_col])
        q_min, q_max = feat_norm[1][charge_col], feat_norm[0][charge_col]
        if self.charge_log:
            self.charge_lo = math.log1p(q_min)
            self.charge_span = math.log1p(q_max) - self.charge_lo + eps
        else:
            self.charge_lo = q_min
            self.charge_span = q_max - q_min + eps

    def __call__(self, x):
        x = x.clone()
        if self.time_noise > 0:
            x[:, self.time_col] += torch.randn(x.size(0)) * self.time_noise
        if self.charge_noise > 0:
            factor = (1.0 + self.charge_noise * torch.randn(x.size(0))).clamp_min(0.0)
            if self.charge_log:
                q = torch.expm1(x[:, self.charge_col] * self.charge_span + self.charge_lo).clamp_min(0.0) * factor
                x[:, self.charge_col] = (torch.log1p(q) - self.charge_lo) / self.charge_span
            else:
                q = (x[:, self.charge_col] * self.charge_span + self.charge_lo) * factor
                x[:, self.charge_col] = (q - self.charge_lo) / self.charge_span
        return x


class _Dequantise:
    """
    The digitiser writes charge on a grid of charge_step and time on a grid of time_step_ns, and a flexible density scored
    on grid values can lower its NLL without limit by spiking on them. So each asked-for hit's target gets uniform noise
    across its grid cell, in raw units (charge before log1p), then is normalised as Normalize does; a fresh draw every time
    the event is loaded. The inputs the model reads are untouched. Hits in the zero-charge cell (raw charge below
    charge_step / 2) are not jittered in charge: they are censored, their target charge set to the cell's upper edge, and
    the head scores the probability of the cell (cherp_ssl/heads.py).
    """
    def __init__(self, feat_norm, apply_log, eps, time_col, charge_col, charge_step, time_step_ns):
        feat_norm, apply_log = _plain(feat_norm), _plain(apply_log)
        if apply_log[time_col]:
            raise ValueError("_Dequantise expects a linear time normalisation")
        self.time_step = time_step_ns / (feat_norm[0][time_col] - feat_norm[1][time_col] + eps)   # one grid step, normalised
        self.charge_step = float(charge_step)
        self.charge_log = bool(apply_log[charge_col])
        q_min, q_max = feat_norm[1][charge_col], feat_norm[0][charge_col]
        if self.charge_log:
            self.charge_lo = math.log1p(q_min)
            self.charge_span = math.log1p(q_max) - self.charge_lo + eps
        else:
            self.charge_lo = q_min
            self.charge_span = q_max - q_min + eps
        self.zero_edge = self._norm_charge(torch.tensor(self.charge_step / 2, dtype=torch.float64)).item()

    def _norm_charge(self, q):
        return ((torch.log1p(q) if self.charge_log else q) - self.charge_lo) / self.charge_span

    def _raw_charge(self, qn):
        v = qn * self.charge_span + self.charge_lo
        return torch.expm1(v) if self.charge_log else v

    def __call__(self, target, asked):
        """target (rows, 2) the clean normalised time and charge, asked (rows,) bool the asked-for hits. Returns (target with
        the asked-for hits dequantised, censored (rows,) bool)."""
        target = target.float().clone()
        t, qn = target[:, 0], target[:, 1]
        q = self._raw_charge(qn.double())
        censored = asked & (q < self.charge_step / 2)
        jitter = asked & ~censored
        t_new = t + (torch.rand_like(t) - 0.5) * self.time_step
        q_new = self._norm_charge((q + (torch.rand_like(q) - 0.5) * self.charge_step).clamp_min(0.0)).float()
        target[:, 0] = torch.where(asked, t_new, t)
        target[:, 1] = torch.where(jitter, q_new, torch.where(censored, torch.full_like(qn, self.zero_edge), qn))
        return target, censored


def view_groups(data):
    """A batch of views (PyG Batch) -> (each row's view number, event * views + view, sorted; the number of views). Every
    event of a batch has the same number of views."""
    num_views = int(data.view_id.max()) + 1
    return data.batch * num_views + data.view_id, data.num_graphs * num_views


def _finish(data, xs, views, masks, hit_flags, weights, targets, dequantise):
    data.x = torch.cat(xs)
    data.view_id = torch.cat(views)
    data.masked = torch.cat(masks)
    data.query_hit = torch.cat(hit_flags)
    data.query_weight = torch.cat(weights)
    data.recon_target, data.censored = dequantise(torch.cat(targets), data.masked & data.query_hit)
    for key in ('pos', 'is_hit', 'pmt_id'):
        if key in data:
            del data[key]
    return data


class PatchReconViews(torch.nn.Module):
    """
    num_student_views masked views of one event. In each, at least ceil(f n) of the event's n hits are masked, f uniform in
    masked_fraction per view, by spheres of radius uniform in patch_radius_cm around the PMTs of random hits not yet masked,
    added one after the other until enough hits are covered (the last can overshoot; at most max_patches), from a table of
    the PMT pairs within the largest radius (pmt_neighbours.py). The hits on a patch PMT are masked (they keep their
    position; the model zeroes their time and charge and sets the masked flag). The unhit PMTs of the patches stay as query
    rows: at most unhit_per_masked times the masked hits of the view, picked at random, each weighted by (unhit patch PMTs)
    / (kept) so the hit term stays a mean over every PMT of the patches. Every other unhit PMT is dropped. The visible hits
    get the noise (_Noise), the asked-for hits' targets the jitter (_Dequantise). Every view keeps the detector frame. Rows per view: the event's hits in their order, then the
    view's unhit queries.
    """
    def __init__(self, feat_norm, apply_log, geometry_file, charge_step, time_step_ns, eps=1e-8, time_col=0, charge_col=1,
                 num_student_views=3, masked_fraction=(0.25, 0.75), patch_radius_cm=(200.0, 600.0), unhit_per_masked=1.0,
                 time_noise_ns=1.0, charge_noise=0.05, max_patches=5000):
        super().__init__()
        self.time_col, self.charge_col = time_col, charge_col
        self.num_student_views = int(num_student_views)
        self.masked_fraction = tuple(_plain(masked_fraction))
        self.patch_radius = tuple(_plain(patch_radius_cm))
        self.unhit_per_masked = unhit_per_masked
        self.max_patches = int(max_patches)
        assert self.num_student_views >= 1
        assert 0 < self.patch_radius[0] <= self.patch_radius[1]
        self.noisy = _Noise(feat_norm, apply_log, eps, time_col, charge_col, time_noise_ns, charge_noise)
        self.dequantise = _Dequantise(feat_norm, apply_log, eps, time_col, charge_col, charge_step, time_step_ns)
        pmt_pos = np.asarray(np.load(geometry_file)["position"], dtype=np.float32)
        self.num_pmts = pmt_pos.shape[0]
        self.neighbours = PMTNeighbours(pmt_pos, self.patch_radius[1])     # built once, shared by forked workers

    def patches(self, hit_pmt):
        """(masked hits (n,) bool, the patch PMTs (num_pmts,) bool) for one view (n >= 1)."""
        n = hit_pmt.numel()
        lo, hi = self.masked_fraction
        k = min(max(int(math.ceil((lo + (hi - lo) * torch.rand(()).item()) * n)), 1), n)
        return self.neighbours.patches(hit_pmt, k, *self.patch_radius, self.max_patches)

    def forward(self, data):
        hits = torch.nonzero(data.is_hit).squeeze(1)
        unhit_rows = torch.nonzero(~data.is_hit).squeeze(1)
        x = data.x[hits]
        n = x.size(0)
        hit_pmt = data.pmt_id[hits]
        unhit_pmt = data.pmt_id[unhit_rows]
        clean_target = x[:, [self.time_col, self.charge_col]].clone()

        xs, views, masks, hit_flags, weights, targets = [], [], [], [], [], []
        for v in range(self.num_student_views):
            if n > 0:
                masked, in_patch = self.patches(hit_pmt)
            else:
                masked, in_patch = torch.zeros(0, dtype=torch.bool), torch.zeros(self.num_pmts, dtype=torch.bool)
            cand = unhit_rows[in_patch[unhit_pmt]]
            keep = min(cand.numel(), int(math.ceil(self.unhit_per_masked * int(masked.sum()))))
            unhit_weight = cand.numel() / keep if keep > 0 else 0.0
            q = data.x[cand[torch.randperm(cand.numel())[:keep]]].clone()
            q[:, [self.time_col, self.charge_col]] = 0.0

            xs += [self.noisy(x), q]
            views.append(torch.full((n + keep,), v, dtype=torch.long))
            masks += [masked, torch.ones(keep, dtype=torch.bool)]
            hit_flags += [torch.ones(n, dtype=torch.bool), torch.zeros(keep, dtype=torch.bool)]
            weights += [masked.to(x.dtype), torch.full((keep,), unhit_weight, dtype=x.dtype)]
            targets += [clean_target, x.new_zeros((keep, 2))]
        return _finish(data, xs, views, masks, hit_flags, weights, targets, self.dequantise)


class FullReconViews(torch.nn.Module):
    """
    One view of the whole event, nothing masked (the track autoencoder). Rows, in this order:
    - every hit, shown: masked False, query_weight 0, with the noise (_Noise);
    - every hit again, asked for: masked True, query_weight 1, time and charge 0, recon_target its time and charge
      (dequantised, _Dequantise);
    - unhit PMTs from the whole detector, asked for: at most unhit_per_hit x the event's hits, picked at random, each
      weighted by (unhit PMTs) / (kept), so the occupancy term stays a mean over every PMT of the detector.
    Every other unhit PMT is dropped.
    """
    def __init__(self, feat_norm, apply_log, charge_step, time_step_ns, eps=1e-8, time_col=0, charge_col=1, unhit_per_hit=1.0,
                 time_noise_ns=1.0, charge_noise=0.05):
        super().__init__()
        self.time_col, self.charge_col = time_col, charge_col
        self.unhit_per_hit = unhit_per_hit
        self.noisy = _Noise(feat_norm, apply_log, eps, time_col, charge_col, time_noise_ns, charge_noise)
        self.dequantise = _Dequantise(feat_norm, apply_log, eps, time_col, charge_col, charge_step, time_step_ns)

    def forward(self, data):
        hits = torch.nonzero(data.is_hit).squeeze(1)
        unhit_rows = torch.nonzero(~data.is_hit).squeeze(1)
        x = data.x[hits]
        n = x.size(0)
        clean_target = x[:, [self.time_col, self.charge_col]].clone()

        keep = min(unhit_rows.numel(), int(math.ceil(self.unhit_per_hit * n)))
        unhit_weight = unhit_rows.numel() / keep if keep > 0 else 0.0
        q_unhit = data.x[unhit_rows[torch.randperm(unhit_rows.numel())[:keep]]].clone()
        q_hit = x.clone()
        q_hit[:, [self.time_col, self.charge_col]] = 0.0
        q_unhit[:, [self.time_col, self.charge_col]] = 0.0

        ones, zeros = (lambda k: torch.ones(k, dtype=torch.bool)), (lambda k: torch.zeros(k, dtype=torch.bool))
        return _finish(data, [self.noisy(x), q_hit, q_unhit], [torch.zeros(2 * n + keep, dtype=torch.long)],
                       [zeros(n), ones(n), ones(keep)], [ones(n), ones(n), zeros(keep)],
                       [x.new_zeros(n), x.new_ones(n), torch.full((keep,), unhit_weight, dtype=x.dtype)],
                       [clean_target, clean_target, x.new_zeros((keep, 2))], self.dequantise)

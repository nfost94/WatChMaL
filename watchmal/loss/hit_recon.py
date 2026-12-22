"""
Loss of the CheRP SSL hit reconstruction (watchmal/engine/graph/pretrain_hit_recon.py, watchmal/model/cherp_ssl/), on the
query rows (masked or asked-for hits and unhit PMTs; dataset/graph/ssl_views.py):
- occupancy: BCE of the hit logit, weighted by query_weight (unhit queries weighted back to all the unhit PMTs they stand for);
- time and charge: the asked-for hits' NLLs, computed by the model's hit head (watchmal/model/cherp_ssl/heads.py: its density
  has learned parameters, so it runs in the model's forward) at the targets dequantise() gives.
Each term is averaged within each view (over its queries, resp. its masked hits), then over the views, so every view (and,
with the same number of views per event, every event) counts the same whatever its number of hits and masked fraction
(since 2026-12-09; before, every query of the batch counted the same, so large, heavily masked views dominated).

loss = occupancy_weight * occupancy + time_weight * time + charge_weight * charge.

dequantise (2026-12-11; the engine calls it before the model): the digitiser writes charge on a grid of charge_step and time
on a grid of time_step_ns, and a flexible density scored on grid values can lower its NLL without limit by spiking on them.
Each masked hit's target gets fresh uniform noise across its grid cell every step, in raw units (charge before log1p),
then is normalised as Normalize does. The inputs the model reads are untouched. Hits in the zero-charge cell (raw charge
below charge_step / 2; all exactly 0 in classification_datatools.h5, 1.86% of hits) are not jittered in charge: they are
censored, their target charge set to the cell's upper edge (charge_step / 2, normalised), and the head scores the
probability of the cell (heads.py).
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from omegaconf import OmegaConf, ListConfig, DictConfig


def _plain(v):
    return OmegaConf.to_container(v, resolve=True) if isinstance(v, (ListConfig, DictConfig)) else v


class HitReconLoss(nn.Module):
    """
    feat_norm, apply_log, eps: Normalize's (interpolated in the config), to go between raw and normalised time and charge.
    charge_step (raw charge units) and time_step_ns: the digitiser's grids (FILL IN from the data, see the config).
    """
    COLUMNS = {"logit": 0, "time_nll": 1, "charge_nll": 2}

    def __init__(
        self,
        feat_norm,
        apply_log,
        charge_step,
        time_step_ns,
        eps=1e-12,
        time_col=0,
        charge_col=1,
        occupancy_weight=1.0,
        time_weight=1.0,
        charge_weight=1.0,
    ):
        super().__init__()
        feat_norm, apply_log = _plain(feat_norm), _plain(apply_log)
        self.occupancy_weight = occupancy_weight
        self.time_weight = time_weight
        self.charge_weight = charge_weight

        self.time_span_ns = feat_norm[0][time_col] - feat_norm[1][time_col]
        if apply_log[time_col]:
            raise ValueError("HitReconLoss.dequantise expects a linear time normalisation")
        self.time_step = time_step_ns / (self.time_span_ns + eps)          # one time grid step, normalised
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

    @torch.no_grad()
    def dequantise(self, target, query_hit):
        """
        target (Q, 2) the clean normalised time and charge at the query rows; query_hit (Q,) bool. Returns (target with the
        hits' time and charge uniformly jittered across their grid cells, censored (Q,) bool: the hits of the zero-charge
        cell, whose target charge is the cell's upper edge). Unhit queries are returned as they are, not censored.
        """
        target = target.float().clone()
        hit = query_hit.bool()
        t, qn = target[:, 0], target[:, 1]
        q = self._raw_charge(qn.double())
        censored = hit & (q < self.charge_step / 2)
        jitter = hit & ~censored

        t_new = t + (torch.rand_like(t) - 0.5) * self.time_step
        q_new = self._norm_charge((q + (torch.rand_like(q) - 0.5) * self.charge_step).clamp_min(0.0)).float()
        target[:, 0] = torch.where(hit, t_new, t)
        target[:, 1] = torch.where(jitter, q_new, torch.where(censored, torch.full_like(qn, self.zero_edge), qn))
        return target, censored

    @staticmethod
    def view_mean(values, weights, view, num_views):
        """Per view sum(weights * values) / sum(weights), then the mean over the views with weight > 0."""
        num = values.new_zeros(num_views).index_add_(0, view, weights * values)
        den = values.new_zeros(num_views).index_add_(0, view, weights)
        used = den > 0
        return (num[used] / den[used]).mean() if bool(used.any()) else values.sum() * 0.0

    def forward(self, hit_out, query_hit, query_weight, query_view, num_views):
        """
        hit_out (Q, heads.NUM_COLUMNS): the hit head at the query rows; query_hit (Q,) bool; query_weight (Q,);
        query_view (Q,) long: each query's view, in [0, num_views). Returns dict(loss, occupancy_loss, time_loss,
        charge_loss).
        """
        hit_out = hit_out.float()
        hit = query_hit.bool()
        is_hit = hit.to(hit_out.dtype)
        weight = query_weight.to(hit_out.dtype)
        bce = F.binary_cross_entropy_with_logits(hit_out[:, 0], is_hit, reduction='none')
        occupancy_loss = self.view_mean(bce, weight, query_view, num_views)
        ##the NLLs of unhit queries are not used (and are zeroed, so nothing non-finite reaches the sums)
        time_nll = torch.where(hit, hit_out[:, 1], torch.zeros_like(is_hit))
        charge_nll = torch.where(hit, hit_out[:, 2], torch.zeros_like(is_hit))
        time_loss = self.view_mean(time_nll, is_hit, query_view, num_views)
        charge_loss = self.view_mean(charge_nll, is_hit, query_view, num_views)

        loss = (self.occupancy_weight * occupancy_loss + self.time_weight * time_loss
                + self.charge_weight * charge_loss)
        return dict(loss=loss, occupancy_loss=occupancy_loss.detach(), time_loss=time_loss.detach(),
                    charge_loss=charge_loss.detach())

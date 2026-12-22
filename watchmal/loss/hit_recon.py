"""
Loss of the CheRP SSL hit reconstruction (watchmal/engine/graph/ssl.py, watchmal/model/cherp_ssl/), on the query rows
(masked or asked-for hits and unhit PMTs; dataset/graph/ssl_views.py):
- occupancy: BCE of the hit logit, the unhit / hit part of the per-PMT likelihood (fiTQun [F1], cherp_ssl/__init__.py),
  weighted by query_weight (unhit queries weighted back to all the unhit PMTs they stand for);
- time and charge: the asked-for hits' NLLs, computed by the model's hit head (watchmal/model/cherp_ssl/heads.py: its density
  has learned parameters, so it runs in the model's forward) at the dequantised targets the views give
  (ssl_views._Dequantise).
Each term is averaged within each view (over its queries, resp. its asked-for hits), then over the views, so every view
(and, with the same number of views per event, every event) counts the same whatever its number of hits and masked
fraction.

loss = occupancy_weight * occupancy + time_weight * time + charge_weight * charge.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class HitReconLoss(nn.Module):
    COLUMNS = {"logit": 0, "time_nll": 1, "charge_nll": 2}

    def __init__(self, occupancy_weight=1.0, time_weight=1.0, charge_weight=1.0):
        super().__init__()
        self.occupancy_weight = occupancy_weight
        self.time_weight = time_weight
        self.charge_weight = charge_weight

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

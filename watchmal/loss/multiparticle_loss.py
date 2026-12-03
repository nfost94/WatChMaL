# -*- coding: utf-8 -*-
"""
Set-prediction loss for multi-particle outputs (CheRPCheRP): Mask2Former / Panda-Detector style.

Per event and per decoder layer, the predicted queries are matched one-to-one to the true
particles with the Hungarian algorithm on a cost of class + mask (BCE + Dice). Matched
queries are then trained on class, mask and per-particle parameters; unmatched queries are
trained towards the no-object class with a reduced weight. With deep supervision the same
matching and loss are applied to every decoder layer's predictions and summed.

Model output (dict): pred_logits (B, Q, C+1), last index = no-object; pred_masks (N, Q)
mask logits per hit in data.x order; pred_params (B, Q, P); aux_outputs: list of the same
for earlier decoder layers.

Targets, attributes of the PyG batch:
  hit_frac    (N, G+1)  each hit's charge fraction per particle slot; last column = noise/other
  part_cls    (B, G)    particle class index per slot
  part_params (B, G, P) per-particle regression targets per slot
  part_valid  (B, G)    which slots hold a real particle

Mask sums over each event's hits use index_add_ over data.batch, so hits are never padded.
"""
from __future__ import annotations
from typing import Any, Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment


class MultiParticleLoss(nn.Module):
    def __init__(
        self,
        num_classes: int,
        param_loss: nn.Module,
        cost_class: float = 1.0,
        cost_mask: float = 1.0,
        cost_dice: float = 1.0,
        weight_class: float = 2.0,
        weight_mask: float = 2.0,
        weight_dice: float = 5.0,
        weight_param: float = 1.0,
        no_object_weight: float = 0.5,
        deep_supervision: bool = True,
    ) -> None:
        super().__init__()
        self.num_classes = int(num_classes)
        self.param_loss = param_loss
        self.cost_class, self.cost_mask, self.cost_dice = cost_class, cost_mask, cost_dice
        self.weight_class, self.weight_mask = weight_class, weight_mask
        self.weight_dice, self.weight_param = weight_dice, weight_param
        self.no_object_weight = no_object_weight
        self.deep_supervision = deep_supervision

    @staticmethod
    def _per_event_sum(values: torch.Tensor, batch: torch.Tensor, batch_size: int) -> torch.Tensor:
        out = torch.zeros((batch_size,) + values.shape[1:], device=values.device, dtype=values.dtype)
        return out.index_add_(0, batch, values)

    def _per_event_outer(self, a: torch.Tensor, t: torch.Tensor, batch: torch.Tensor, batch_size: int) -> torch.Tensor:
        # sum over each event's hits of a[n, q] * t[n, g] -> (B, Q, G), one particle slot at a time
        return torch.stack(
            [self._per_event_sum(a * t[:, g:g + 1], batch, batch_size) for g in range(t.size(1))], dim=-1
        )

    def _match(self, cost: torch.Tensor, part_valid: torch.Tensor) -> Tuple[torch.Tensor, ...]:
        cost_np = cost.detach().cpu().numpy()
        valid_np = part_valid.cpu().numpy()
        b_idx, q_idx, g_idx = [], [], []
        for b in range(cost_np.shape[0]):
            cols = np.flatnonzero(valid_np[b])
            if cols.size == 0:
                continue
            rows, c = linear_sum_assignment(cost_np[b][:, cols])
            b_idx.extend([b] * len(rows))
            q_idx.extend(rows.tolist())
            g_idx.extend(cols[c].tolist())
        to = lambda v: torch.as_tensor(v, dtype=torch.long, device=cost.device)
        return to(b_idx), to(q_idx), to(g_idx)

    def _layer_loss(self, out: Dict[str, Any], batch, hit_frac, part_cls, part_params, part_valid, n_hits):
        logits, mask_logits, params = out['pred_logits'], out['pred_masks'], out['pred_params']
        batch_size, num_queries, _ = logits.shape

        # per (event, query, slot) mask terms, summed over the event's hits
        prob_hit = torch.sigmoid(mask_logits)
        neg_log_p = F.softplus(-mask_logits)        # -log sigmoid(x)
        neg_log_1mp = F.softplus(mask_logits)       # -log(1 - sigmoid(x))
        bce = (self._per_event_outer(neg_log_p, hit_frac, batch, batch_size)
               + self._per_event_sum(neg_log_1mp, batch, batch_size).unsqueeze(-1)
               - self._per_event_outer(neg_log_1mp, hit_frac, batch, batch_size)) / n_hits.view(-1, 1, 1)
        inter = self._per_event_outer(prob_hit, hit_frac, batch, batch_size)
        p_sum = self._per_event_sum(prob_hit, batch, batch_size)
        t_sum = self._per_event_sum(hit_frac, batch, batch_size)
        dice = 1.0 - (2.0 * inter + 1.0) / (p_sum.unsqueeze(-1) + t_sum.unsqueeze(1) + 1.0)

        class_prob = logits.softmax(dim=-1)
        cls_cost = -class_prob.gather(2, part_cls.clamp(min=0).unsqueeze(1).expand(-1, num_queries, -1))
        cost = self.cost_class * cls_cost + self.cost_mask * bce + self.cost_dice * dice
        b_idx, q_idx, g_idx = self._match(cost, part_valid)

        # class: matched queries -> true class, all others -> no-object (down-weighted)
        target_cls = torch.full((batch_size, num_queries), self.num_classes, dtype=torch.long, device=logits.device)
        weights = torch.full((batch_size, num_queries), self.no_object_weight, device=logits.device)
        target_cls[b_idx, q_idx] = part_cls[b_idx, g_idx]
        weights[b_idx, q_idx] = 1.0
        ce = F.cross_entropy(logits.reshape(-1, self.num_classes + 1), target_cls.reshape(-1), reduction='none')
        loss_class = (ce * weights.reshape(-1)).sum() / weights.sum()

        param_terms: Dict[str, torch.Tensor] = {}
        if b_idx.numel() > 0:
            loss_mask = bce[b_idx, q_idx, g_idx].mean()
            loss_dice = dice[b_idx, q_idx, g_idx].mean()
            result = self.param_loss(params[b_idx, q_idx], part_params[b_idx, g_idx])
            loss_param, param_terms = result if isinstance(result, tuple) else (result, {})
        else:
            loss_mask = loss_dice = loss_param = logits.sum() * 0.0

        total = (self.weight_class * loss_class + self.weight_mask * loss_mask
                 + self.weight_dice * loss_dice + self.weight_param * loss_param)
        terms = {'class': loss_class.detach(), 'mask': loss_mask.detach(),
                 'dice': loss_dice.detach(), 'param': loss_param.detach()}
        terms.update({f'param_{k}': v for k, v in param_terms.items()})
        return total, terms

    def forward(self, out: Dict[str, Any], data) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        batch_size = out['pred_logits'].size(0)
        part_cls = data.part_cls.view(batch_size, -1).long()
        num_slots = part_cls.size(1)
        part_params = data.part_params.view(batch_size, num_slots, -1)
        part_valid = data.part_valid.view(batch_size, num_slots).bool()
        hit_frac = data.hit_frac[:, :num_slots]
        batch = data.batch
        n_hits = torch.bincount(batch, minlength=batch_size).clamp(min=1).to(hit_frac.dtype)

        layers = [out] + (list(out.get('aux_outputs', [])) if self.deep_supervision else [])
        total, terms = 0.0, {}
        for i, layer_out in enumerate(layers):
            layer_total, layer_terms = self._layer_loss(layer_out, batch, hit_frac, part_cls,
                                                        part_params, part_valid, n_hits)
            total = total + layer_total
            if i == 0:
                terms = layer_terms
        return total, terms

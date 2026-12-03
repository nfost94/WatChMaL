# -*- coding: utf-8 -*-
"""
Particle type and regression targets for a single particle, with learned uncertainty weighting.

Same inputs as ClassRegressGeometricMeanLoss (class_regress_loss.py):

preds   (B, C + P): first C columns are class logits, the rest the regression outputs.
targets (B, 1 + P): first column is the class index (stored as a float in data.y, so it is
                    rounded before use), the rest the regression targets.

The terms are the ones the geometric mean combines: the regression loss's heads, then its derived
terms, then cross-entropy ("class"). Each term i is weighted by a learned log-variance,

    L_i / sigma_i + log1p(sigma_i),    sigma_i = exp(log_var_i)

(the form of MultiTaskLoss) and the total is the mean over the terms.

`regression_loss` is the same block as in the geometric-mean config (a GeometricMeanLoss). Only its
layout (head_dims, head_names, loss_types, delta, derived_terms) is used, to compute the per-term
losses with the graph kept; its forward is never called.

The log_vars are parameters of the model, not of this loss: the worker builds the optimizer and the
scheduler before the loss, the checkpoint holds the model's state dict, and DDP wraps the model.
SingleParticleLearnedEngine registers them on the model and sets `log_vars` here (configure_loss).
"""
from __future__ import annotations
from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from watchmal.loss.multitask_loss import _LOSS_REGISTRY


class ClassRegressLearnedWeightLoss(nn.Module):
    def __init__(self, num_classes: int, regression_loss: nn.Module) -> None:
        super().__init__()
        self.num_classes = int(num_classes)
        self.regression_loss = regression_loss
        # set by the engine: one entry per term, in the order of term_names
        self.register_parameter('log_vars', None)

    @property
    def term_names(self):
        reg = self.regression_loss
        names = [reg.head_names[i] for i, d in enumerate(reg.head_dims) if d > 0]
        names += [term['name'] for term in reg.derived_terms]
        return names + ['class']

    @property
    def num_terms(self) -> int:
        return len(self.term_names)

    def _regression_terms(self, preds: torch.Tensor, targets: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Unweighted per-term regression losses, in the order of GeometricMeanLoss.forward, graph kept."""
        reg = self.regression_loss
        terms: Dict[str, torch.Tensor] = {}
        pred_slices, true_slices = {}, {}
        start = 0
        for i, dim in enumerate(reg.head_dims):
            if dim == 0:
                continue
            end = start + dim
            name = reg.head_names[i]
            pred_slices[name], true_slices[name] = preds[:, start:end], targets[:, start:end]
            terms[name] = reg._head_loss(i, pred_slices[name], true_slices[name])
            start = end

        for term in reg.derived_terms:
            source = term['source_head']
            y_pred = F.normalize(pred_slices[source], p=2, dim=-1, eps=reg.eps)
            y_true = F.normalize(true_slices[source], p=2, dim=-1, eps=reg.eps)
            loss_fn = _LOSS_REGISTRY[term['loss_type']]
            terms[term['name']] = loss_fn(y_pred, y_true, term.get('delta', 1.0), reg.reduction)
        return terms

    def forward(self, preds: torch.Tensor, targets: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        if self.log_vars is None:
            raise RuntimeError("log_vars not set: use SingleParticleLearnedEngine, which registers them on the model "
                               "and hands them to this loss in configure_loss")

        logits = preds[:, :self.num_classes]
        target_class = targets[:, 0].round().long()

        terms = self._regression_terms(preds[:, self.num_classes:], targets[:, 1:])
        terms['class'] = F.cross_entropy(logits, target_class)

        if self.log_vars.numel() != len(terms):
            raise ValueError(f"log_vars has {self.log_vars.numel()} entries, the loss has {len(terms)} terms "
                             f"{list(terms)}")

        total = 0.0
        logged: Dict[str, torch.Tensor] = {}
        for k, (name, loss_k) in enumerate(terms.items()):
            sigma = torch.exp(self.log_vars[k])
            total = total + loss_k / sigma + torch.log1p(sigma)
            logged[name] = loss_k.detach()
        total = total / len(terms)

        for k, name in enumerate(terms):
            # a copy: get_reduced reduces the metrics tensors in place, a view would reduce the parameter itself
            logged[f'log_var_{name}'] = self.log_vars[k].detach().clone()
        return total, logged

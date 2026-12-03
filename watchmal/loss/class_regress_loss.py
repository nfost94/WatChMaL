# -*- coding: utf-8 -*-
"""
Particle type and regression targets for a single particle, in one geometric mean.

preds   (B, C + P): first C columns are class logits, the rest the regression outputs.
targets (B, 1 + P): first column is the class index (stored as a float in data.y, so it is
                    rounded before use), the rest the regression targets.

The regression part is handled by an existing loss, e.g. GeometricMeanLoss, which returns
(loss, head_losses) with loss = exp(mean_i log L_i) over its k terms (heads + derived terms).
Cross-entropy is folded in as one more term of that geometric mean:

    total = exp((k log L_reg + log CE) / (k + 1))
"""
from __future__ import annotations
from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class ClassRegressGeometricMeanLoss(nn.Module):
    def __init__(self, num_classes: int, regression_loss: nn.Module, eps: float = 1e-8) -> None:
        super().__init__()
        self.num_classes = int(num_classes)
        self.regression_loss = regression_loss
        self.eps = eps

    def forward(self, preds: torch.Tensor, targets: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        logits = preds[:, :self.num_classes]
        target_class = targets[:, 0].round().long()
        loss_class = F.cross_entropy(logits, target_class)

        result = self.regression_loss(preds[:, self.num_classes:], targets[:, 1:])
        loss_reg, terms = result if isinstance(result, tuple) else (result, {})
        k = max(len(terms), 1)

        total = torch.exp(
            (k * torch.log(loss_reg.clamp(min=self.eps)) + torch.log(loss_class.clamp(min=self.eps))) / (k + 1)
        )
        terms = dict(terms)
        terms['class'] = loss_class.detach()
        return total, terms

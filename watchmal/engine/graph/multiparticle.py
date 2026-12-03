
# basic imports
import numpy as np

# Nn imports
import torch

# watchmal imports
from watchmal.engine.graph.reconstruction import ReconstructionEngine

from watchmal.utils.logging_utils_caverns import setup_logging

log = setup_logging(__name__)


class MultiParticleEngine(ReconstructionEngine):
    """
    Engine for set-prediction models (CheRPCheRP) trained with MultiParticleLoss.

    The per-hit and per-particle truth live on the PyG batch itself (hit_frac, part_cls,
    part_params, part_valid), so the loss is given the whole batch rather than self.target.

    At test time each event's predictions are stored as a fixed-size (Q, C+1+P) block of
    per-query class probabilities and parameters, and the truth as a (G, P+2) block of
    [class, params, valid] per particle slot, so the base evaluate/gather/save path works
    unchanged. Hit masks are not saved.
    """
    def __init__(
        self,
        target_key,
        model,
        rank,
        device,
        dump_path,
        wandb_run=None,
        dataset=None,
    ):
        super().__init__(
            target_key,
            model,
            rank,
            device,
            dump_path,
            wandb_run=wandb_run,
            dataset=dataset
        )

    def forward(self, forward_type='train'):
        metrics = {}
        outputs = {}
        grad_enabled = forward_type == 'train'

        with torch.set_grad_enabled(grad_enabled):

            model_out = self.model(self.data)
            loss, terms = self.criterion(model_out, self.data)

            metrics['loss'] = loss
            metrics.update({f'loss_{name}': v for name, v in terms.items()})

            probs = model_out['pred_logits'].softmax(dim=-1)
            batch_size = probs.size(0)
            part_valid = self.data.part_valid.view(batch_size, -1).float()
            outputs['n_pred_particles'] = (probs.argmax(dim=-1) != probs.size(-1) - 1).float().sum(dim=-1).mean()
            outputs['n_true_particles'] = part_valid.sum(dim=-1).mean()

            if forward_type == 'test':
                num_slots = part_valid.size(1)
                outputs['pred'] = torch.cat([probs, model_out['pred_params']], dim=-1)
                self.target = torch.cat([
                    self.data.part_cls.view(batch_size, num_slots, 1).float(),
                    self.data.part_params.view(batch_size, num_slots, -1),
                    part_valid.unsqueeze(-1),
                ], dim=-1)

        return outputs, metrics

    def to_disk_data_reformat(self, preds, targets, indices):
        n_class_cols = self.criterion.num_classes + 1   # particle classes + no-object
        res = {
            'pred_class_probs': preds[..., :n_class_cols],
            'pred_params': preds[..., n_class_cols:],
            'true_class': targets[..., 0].astype(np.int64),
            'true_params': targets[..., 1:-1],
            'true_valid': targets[..., -1].astype(bool),
        }
        if indices is not None:
            res['indices'] = np.array(indices).flatten()
        return res

    def make_plots(self, preds, targets, prefix_plot_name):
        log.info("No evaluation plots for multi-particle outputs yet; predictions are saved to disk.")

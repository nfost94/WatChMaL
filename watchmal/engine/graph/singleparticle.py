
# basic imports
import numpy as np

# Nn imports
import torch

# watchmal imports
from watchmal.engine.graph.reconstruction import ReconstructionEngine

from watchmal.utils.logging_utils_caverns import setup_logging

log = setup_logging(__name__)


class SingleParticleEngine(ReconstructionEngine):
    """
    Engine for a single-particle network predicting particle type and regression targets
    together, trained with ClassRegressGeometricMeanLoss.

    Model output (B, C + P): C class logits, then P regression outputs.
    Target data.y (B, 1 + P): class index, then the P regression targets.
    target_names: one name per target column, class first (e.g. ["class", "px", ..., "t"]).

    Same training path as the regression engine; evaluation saves predictions at their own
    width (C + P) instead of reshaping them to the target width, and plots only the
    regression columns. The number of classes is read from the loss (criterion.num_classes).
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
        output_center=0,
        output_scale=1
    ):
        """
        Parameters
        ==========
        target_key : string
            Name of the key for the target values in the dictionary returned by the dataloader
        model
            `nn.module` object that contains the full network that the engine will use in training or evaluation.
        rank : int
            The rank of process among all spawned processes (in multiprocessing mode).
        gpu : int
            The gpu that this process is running on.
        dump_path : string
            The path to store outputs in.
        output_center : float
            Value to subtract from target values
        output_scale : float
            Value to divide target values by
        """
        # create the directory for saving the log and dump files
        super().__init__(
            target_key,
            model,
            rank,
            device,
            dump_path,
            wandb_run=wandb_run,
            dataset=dataset
        )


        self.output_center = output_center # define for the cnn. No idea when it is used
        self.output_scale = output_scale   # neither why to do scaling this way


    def make_plots(self, preds, targets, prefix_plot_name):
        preds = np.concatenate(preds, axis=0) if isinstance(preds, list) else np.asarray(preds)
        targets = np.concatenate(targets, axis=0) if isinstance(targets, list) else np.asarray(targets)
        num_classes = self.criterion.num_classes

        accuracy = float((preds[:, :num_classes].argmax(axis=1) == np.rint(targets[:, 0])).mean())
        log.info(f"Particle-type accuracy: {accuracy:.4f}")

        # Plotting utilities live in a separate WatChMaL viz repo and are not shipped
        # here; import lazily so a run without them degrades to "no plots" rather than
        # failing to import the engine.
        try:
            from watchmal.utils.viz_utils import preds_targets_histogram
        except ImportError:
            log.warning("viz_utils not available; skipping evaluation plots.")
            return

        pred_params, true_params = preds[:, num_classes:], targets[:, 1:]

        # Denormalizing the regression columns (target_norm row 0 = max, row 1 = min; column 0 is the class)
        if self.target_norm is not None:
            norm = np.asarray(self.target_norm)[:, 1:]
            pred_params = norm[1] + (norm[0] - norm[1]) * pred_params
            true_params = norm[1] + (norm[0] - norm[1]) * true_params

        # Plots
        for i, i_target_name in enumerate(self.target_names[1:]):

            i_preds       = pred_params[:, i]
            i_targets     = true_params[:, i]

            plot_name = prefix_plot_name + f"tgt_vs_out_{i_target_name}"
            preds_targets_histogram(
                self.wandb_run,
                i_preds,
                i_targets,
                target_name=i_target_name,
                fill=False,
                element='step',
                log_yscale=False,
                folder_path=self.dump_path,
                plot_name=plot_name
            )

    def to_disk_data_reformat(self, preds, targets, indices):
        # preds keep their own width (C + P), targets theirs (1 + P); no reshape to len(target_names)
        preds = np.concatenate(preds, axis=0) if isinstance(preds, list) else np.asarray(preds)
        targets = np.concatenate(targets, axis=0) if isinstance(targets, list) else np.asarray(targets)
        num_classes = self.criterion.num_classes

        logits = preds[:, :num_classes]
        class_probs = np.exp(logits - logits.max(axis=1, keepdims=True))
        class_probs /= class_probs.sum(axis=1, keepdims=True)

        res = {
            'preds': preds,
            'targets': targets,
            'pred_class_probs': class_probs,
            'pred_params': preds[:, num_classes:],
            'true_class': np.rint(targets[:, 0]).astype(np.int64),
            'true_params': targets[:, 1:],
        }

        # Indices are 1D, so concatenating them is equivalent to flattening.
        if indices is not None:
            res['indices'] = np.array(indices).flatten()

        return res



    def forward(self, forward_type='train'):
        """
        Compute predictions and metrics for a batch of data

        Parameters
        ==========
        train : bool
            Whether in training mode, requiring computing gradients for backpropagation

        Returns
        =======
        dict
            Dictionary containing loss and predicted values
        """

        metrics = {}
        outputs = {}
        grad_enabled = True if forward_type == 'train' else False

        with torch.set_grad_enabled(grad_enabled):

            model_out = self.model(self.data)

            # GeometricMeanLoss/MultiTaskLoss return (loss, head_losses) so the per-head
            # breakdown can be logged too; a plain scalar-returning loss still works
            # unchanged. This is engine-side handling only -- it doesn't touch model_out.
            result = self.criterion(model_out, self.target)
            if isinstance(result, tuple):
                loss, head_losses = result
            else:
                loss, head_losses = result, {}

            # Log data about the outputs
            outputs['pred_min']    = model_out.min()
            outputs['pred_max']    = model_out.max()
            outputs['pred_mean']   = model_out.mean()
            outputs['pred_median'] = model_out.median()

            # Log data about the metrics
            metrics['loss']     = loss
            metrics.update({f'loss_{name}': v for name, v in head_losses.items()})

            # Particle-type accuracy of the batch: class logits come first in model_out,
            # the class index is target column 0
            num_classes = self.criterion.num_classes
            metrics['accuracy'] = (model_out[:, :num_classes].argmax(dim=1)
                                   == self.target[:, 0].round().long()).float().mean()

            # Scalar momentum: whether the model learns the scale or regresses to the mean
            metrics.update(self.momentum_scale_metrics(model_out))

            if forward_type == 'test':
                outputs['pred'] = model_out

        # metrics and potentially outputs are still on the computational graph
        return outputs, metrics

    def momentum_scale_metrics(self, model_out):
        """
        The batch's scalar momentum p = |(px, py, pz)| against the target's, from the loss's 'momentum' head:
            p_scale_slope: the least-squares slope of log p_pred on log p_true; 1 when the predictions follow the true
                momentum, below 1 when they shrink towards the training mean, near 0 when the scale isn't learned;
            p_bias: the median of p_pred / p_true - 1;
            p_res68: the 68th percentile of |p_pred / p_true - 1|.
        Ratios and the log-log slope don't change under a scale common to the momentum components, so the normalised
        values serve as they are, as long as Normalize's target_norm min for momentum is 0 (an offset would need the
        inverse transform). Events below 5% of the batch's median true momentum are left out of the slope, where
        log p's leverage is largest. {} when the loss has no 'momentum' head.
        """
        regression = getattr(self.criterion, 'regression_loss', None)
        names = list(getattr(regression, 'head_names', []))
        if 'momentum' not in names:
            return {}
        i = names.index('momentum')
        offset = int(sum(regression.head_dims[:i]))
        num_classes = self.criterion.num_classes
        with torch.no_grad():
            p_pred = model_out[:, num_classes + offset:num_classes + offset + 3].detach().float().norm(dim=1)
            p_true = self.target[:, 1 + offset:1 + offset + 3].detach().float().norm(dim=1)
            keep = p_true > 0.05 * p_true.median()
            p_pred, p_true = p_pred[keep], p_true[keep]
            r = p_pred / p_true - 1
            x, y = p_true.log(), p_pred.clamp(min=1e-6).log()
            x, y = x - x.mean(), y - y.mean()
            return {'p_scale_slope': (x * y).sum() / (x * x).sum().clamp(min=1e-12),
                    'p_bias': r.median(),
                    'p_res68': r.abs().quantile(0.68)}

    def scale_values(self, data):
        scaled = (data - self.output_center) / self.output_scale
        return scaled

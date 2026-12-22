"""
CheRP SSL training by hit reconstruction, with watchmal/loss/hit_recon.py (HitReconLoss) and the views of
watchmal/dataset/graph/ssl_views.py (PatchReconViews: masked; FullReconViews: the whole event). No targets are used: the
dataset's targets are loaded and ignored.

Model contract (watchmal/model/cherp_ssl/track_ssl.py): forward(x, batch, batch_size, masked, target, censored) ->
(Q, NUM_COLUMNS), the hit head's columns (heads.py COLUMNS: hit logit, time and charge NLLs, medians, 16 / 84% quantiles, dark
fraction) at the query rows x[masked], in that order. batch is the view of each row (event * views + view, sorted) and
batch_size the number of views; masked marks the query rows; target and censored are the loss's dequantised targets at the
query rows (HitReconLoss.dequantise; the head's density has learned parameters, so the NLLs are computed in the model's
forward). The model also leaves a scalar self.penalty after each forward (its overlap penalty): its gradient is added to the
loss's, its value is not, so the reported losses, and the checkpoint chosen on them, stay the plain ones. It is logged as
`penalty` beside the diagnostics.

Per step, on the GPU: the views per event (view_id.max() + 1: the same for every event of a batch), the views' ids, the
query rows, the model on every view in one forward, the loss. Each gradient is clipped to clip_grad by its own norm.

Logged beside the loss terms (outputs, no gradient), all positive so they can go on a log axis:
- time_resolution_ns: the geometric mean over the asked-for hits of the predicted half 16-84% width of the time (that of the
  brightest track's direct peak), in ns (time_span_ns: the Normalize time range, 1 unit);
- time_rms_ratio, charge_rms_ratio: the RMS error of the predicted median time / charge over the asked-for hits, divided by
  that of each view's mean over its shown hits (the baseline prediction); below 1 beats the baseline; the targets are the
  dequantised ones;
- dark_fraction: the mean share of the dark floor in the expected light over the asked-for hits;
- occupancy_ratio: occupancy_loss divided by the BCE of each view's own weighted hit fraction over its queries (an oracle
  constant per view), both averaged per view; below 1 beats it. The RMS ratios pool every asked-for hit of the batch.
Validation runs the same views and loss.
"""

import torch
from hydra.utils import instantiate

from watchmal.engine.graph.reconstruction import ReconstructionEngine
from watchmal.utils.logging_utils_caverns import setup_logging

log = setup_logging(__name__)


class PretrainHitReconEngine(ReconstructionEngine):
    def __init__(
        self,
        target_key,
        model,
        rank,
        device,
        dump_path,
        wandb_run=None,
        dataset=None,
        clip_grad=3.0,
        time_span_ns=1350.0,
    ):
        super().__init__(
            target_key=target_key,
            model=model,
            rank=rank,
            device=device,
            dump_path=dump_path,
            wandb_run=wandb_run,
            dataset=dataset,
        )
        self.clip_grad = clip_grad
        self.time_span_ns = time_span_ns

    # ---- set-up ---- #

    def configure_optimizers(self, optimizer_config):
        """Trainable parameters only, in two groups: weight matrices (ndim >= 2) take the config's weight_decay;
        norm parameters (LayerNorm/DyT alpha, weight, bias), biases and other 1-D parameters take none."""
        params = [p for p in self.module.parameters() if p.requires_grad]
        decay = [p for p in params if p.ndim >= 2]
        no_decay = [p for p in params if p.ndim < 2]
        # partial, then called: passed through instantiate, the group dicts would become DictConfigs
        self.optimizer = instantiate(optimizer_config, _partial_=True)(
            [{"params": decay}, {"params": no_decay, "weight_decay": 0.0}])
        log.info(f"Parameters passed to optimizer: {sum(p.numel() for p in decay)} with weight decay, "
                 f"{sum(p.numel() for p in no_decay)} without")

    def configure_loss(self, loss_config):
        self.criterion = instantiate(loss_config).to(self.device)

    # ---- forward / backward ---- #

    def forward(self, forward_type='train'):
        data = self.data
        num_views = int(data.view_id.max()) + 1
        num_groups = data.num_graphs * num_views

        groups = data.batch * num_views + data.view_id
        query = torch.nonzero(data.masked).squeeze(1)

        query_hit = data.query_hit[query]
        query_weight = data.query_weight[query]
        target, censored = self.criterion.dequantise(data.recon_target[query], query_hit)

        hit_out = self.model(data.x, groups, num_groups, data.masked, target, censored)   # rows in the order of query
        losses = self.criterion(hit_out, query_hit, query_weight, groups[query], num_groups)

        outputs = self.diagnostics(data, groups, query, hit_out, query_hit, query_weight, target, num_groups, losses)
        metrics = {k: losses[k] for k in ('loss', 'occupancy_loss', 'time_loss', 'charge_loss')}
        penalty = self.module.penalty
        metrics['loss'] = metrics['loss'] + (penalty - penalty.detach())
        outputs['penalty'] = penalty.detach()
        return outputs, metrics

    @torch.no_grad()
    def diagnostics(self, data, groups, query, hit_out, query_hit, query_weight, target, num_groups, losses):
        hit_out = hit_out.float()
        is_hit = query_hit.float()
        n_hit = is_hit.sum().clamp_min(1.0)

        ##each view's mean time / charge over its visible hits: the baseline prediction
        visible = (data.query_hit & ~data.masked).float()
        sums = data.x.new_zeros((num_groups, 2)).index_add_(0, groups, data.x[:, :2].float() * visible.unsqueeze(1))
        counts = data.x.new_zeros(num_groups).index_add_(0, groups, visible)
        baseline = (sums / counts.clamp_min(1.0).unsqueeze(1))[groups[query]]

        def rms(pred, true):
            return torch.sqrt((is_hit * (pred - true) ** 2).sum() / n_hit)

        ##the oracle occupancy baseline: each view's own weighted hit fraction over its queries
        g = groups[query]
        w = query_weight.float()
        frac = (hit_out.new_zeros(num_groups).index_add_(0, g, w * is_hit)
                / hit_out.new_zeros(num_groups).index_add_(0, g, w).clamp_min(1e-8))[g].clamp(1e-6, 1 - 1e-6)
        bce0 = -(is_hit * torch.log(frac) + (1.0 - is_hit) * torch.log1p(-frac))
        occupancy_baseline = self.criterion.view_mean(bce0, w, g, num_groups)   # averaged per view, as the loss

        half_width = (0.5 * (hit_out[:, 6] - hit_out[:, 5])).clamp_min(1e-12)
        return {
            'time_resolution_ns': torch.exp((is_hit * torch.log(half_width)).sum() / n_hit) * self.time_span_ns,
            'time_rms_ratio': rms(hit_out[:, 3], target[:, 0]) / rms(baseline[:, 0], target[:, 0]).clamp_min(1e-12),
            'charge_rms_ratio': rms(hit_out[:, 4], target[:, 1]) / rms(baseline[:, 1], target[:, 1]).clamp_min(1e-12),
            'occupancy_ratio': losses['occupancy_loss'].float() / occupancy_baseline.clamp_min(1e-12),
            'dark_fraction': (is_hit * hit_out[:, 9]).sum() / n_hit,
        }

    def backward(self):
        """Optimiser step with per-parameter clipping (each gradient to clip_grad by its own norm)."""
        self.optimizer.zero_grad()
        self.loss.backward()
        if self.clip_grad:
            for p in self.module.parameters():
                if p.grad is not None:
                    p.grad.mul_(torch.clamp(self.clip_grad / (p.grad.norm(2) + 1e-6), max=1.0))
        self.optimizer.step()

    # ---- not used by the pre-training ---- #

    def to_disk_data_reformat(self, *args, **kwargs):
        raise NotImplementedError("PretrainHitReconEngine has no predictions to save")

    def make_plots(self, *args, **kwargs):
        raise NotImplementedError("PretrainHitReconEngine has no predictions to plot")

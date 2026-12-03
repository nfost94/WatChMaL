
# basic imports
import torch
import torch.nn as nn

# watchmal imports
from watchmal.engine.graph.singleparticle import SingleParticleEngine

from watchmal.utils.logging_utils_caverns import setup_logging

log = setup_logging(__name__)


class SingleParticleLearnedEngine(SingleParticleEngine):
    """
    SingleParticleEngine for ClassRegressLearnedWeightLoss: the loss's learned log-variances
    (one per term) live on the model.

    Why on the model: the worker builds the optimizer and the scheduler before the loss, the
    checkpoint saves the model's state dict and DDP wraps the model, so a parameter held in the
    loss would not be optimised, saved or synchronised.

    - __init__ registers `log_vars` (zeros, sigma = 1) on the model. It is added after DDP was
      built, so DDP does not know it: backward all-reduces its gradient by hand.
    - configure_loss hands `log_vars` to the loss and checks the number of terms.
    - forward is SingleParticleEngine's; the loss returns the unweighted per-term losses and the
      log_var values, logged as loss_<term> and loss_log_var_<term>.

    num_loss_terms: heads + derived terms + the class term of the loss (4 for class, momentum,
    vertex, direction).
    """
    def __init__(
        self,
        target_key,
        model,
        rank,
        device,
        dump_path,
        num_loss_terms,
        wandb_run=None,
        dataset=None,
        output_center=0,
        output_scale=1
    ):
        super().__init__(
            target_key,
            model,
            rank,
            device,
            dump_path,
            wandb_run=wandb_run,
            dataset=dataset,
            output_center=output_center,
            output_scale=output_scale
        )
        self.module.log_vars = nn.Parameter(torch.zeros(int(num_loss_terms), device=self.device))

    def configure_loss(self, loss_config):
        super().configure_loss(loss_config)
        n_terms = self.criterion.num_terms
        if n_terms != self.module.log_vars.numel():
            raise ValueError(f"num_loss_terms is {self.module.log_vars.numel()} but the loss has {n_terms} terms "
                             f"{self.criterion.term_names}")
        self.criterion.log_vars = self.module.log_vars
        log.info(f"Learned loss weights on the model: log_vars for {self.criterion.term_names}")

    def backward(self):
        """Backward pass; the log_vars gradient is averaged over the ranks before the step."""
        self.optimizer.zero_grad()
        self.loss.backward()
        if self.is_distributed:
            grad = self.module.log_vars.grad
            torch.distributed.all_reduce(grad)
            grad.div_(self.n_gpus)
        self.optimizer.step()

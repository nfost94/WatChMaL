"""
Learning-rate schedulers not provided by torch.
"""

import math

from torch.optim.lr_scheduler import LRScheduler


class WarmupStableDecay(LRScheduler):
    """
    Warmup-stable-decay (WSD): a linear warmup to peak_lr over warmup_steps, peak_lr held constant, then a
    1 - sqrt cooldown to 0 over the last decay_steps, reaching 0 at total_steps (Hagele et al. 2024, "Scaling
    Laws and Compute-Optimal Training Beyond Fixed Training Durations"). Stepped once per optimizer step, like
    OneCycleLR, and like OneCycleLR it sets the learning rate itself: the optimizer's lr is not used.

    The checkpointed state is only the step count, so a run restored from a checkpoint follows the schedule
    in its config: a cooldown can be branched off any checkpoint of the constant phase by restoring it with
    total_steps - decay_steps set to the checkpoint's step.

    Parameters
    ==========
    optimizer : torch.optim.Optimizer
    peak_lr : float
        Learning rate of the constant phase.
    total_steps : int
        Step at which the cooldown reaches 0. Stepping past it raises, as OneCycleLR does.
    decay_steps : int
        Length of the cooldown, ending at total_steps.
    warmup_steps : int
        Length of the linear warmup. The default, 2 / (1 - beta2) for Adam's beta2 = 0.999, covers the steps
        where Adam's second-moment estimate is still unreliable (Ma & Yarats 2021).
    """
    def __init__(self, optimizer, peak_lr, total_steps, decay_steps, warmup_steps=2000, last_epoch=-1):
        if not 0 <= warmup_steps <= total_steps - decay_steps <= total_steps:
            raise ValueError(f"Need 0 <= warmup_steps ({warmup_steps}) <= total_steps - decay_steps "
                             f"({total_steps - decay_steps}) <= total_steps ({total_steps})")
        self.peak_lr = peak_lr
        self.total_steps = total_steps
        self.decay_steps = decay_steps
        self.warmup_steps = warmup_steps
        super().__init__(optimizer, last_epoch)

    def lr_factor(self, step):
        """The learning rate at step, as a fraction of peak_lr."""
        if step > self.total_steps:
            raise ValueError(f"Stepped {step} times, past total_steps = {self.total_steps}")
        if step < self.warmup_steps:
            return (step + 1) / self.warmup_steps
        decay_start = self.total_steps - self.decay_steps
        if step < decay_start:
            return 1.0
        return 1.0 - math.sqrt((step - decay_start) / self.decay_steps)

    def get_lr(self):
        return [self.peak_lr * self.lr_factor(self.last_epoch)] * len(self.optimizer.param_groups)

    _STATE_KEYS = ("last_epoch", "_step_count", "_last_lr")

    def state_dict(self):
        # the step count only: the schedule's parameters come from the config of the run that restores it
        return {key: self.__dict__[key] for key in self._STATE_KEYS}

    def load_state_dict(self, state_dict):
        # also takes only the step count from another scheduler's state (e.g. a OneCycleLR checkpoint)
        self.__dict__.update({key: state_dict[key] for key in self._STATE_KEYS if key in state_dict})

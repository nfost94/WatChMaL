"""
Main file used for running the code.

Single entry point for the unified WatChMaL core. Everything here is model-family
agnostic: the parent process settles the seed, optionally initialises wandb, optionally
prebuilds an in-memory dataset, then spawns the single worker
(watchmal/entrypoints/run.py) once per GPU. There is no longer a `core:` switch - CNN,
graph and multi-ring runs all go through the same worker and the same engine base; a
model family is selected purely by the hydra `engine`/`model`/`data` configs.

The worker signature is `run(rank, gpu_list, dataset, wandb_run_info, hydra_config,
global_hydra_config)`. `dataset` is non-None only for in-memory (pyg) datasets prebuilt
here so each worker does not reload them; `wandb_run_info` is a plain dict of picklable
identifiers (id/entity/project/dir), non-None only when wandb is enabled -- not a live
wandb.Run, since a Run's IPC connection to its background service process doesn't survive
being pickled through mp.spawn. The parent finishes its own run before spawning; rank 0
re-attaches to the same run id from inside its own process (see run.py).
"""

# hydra imports
import hydra
from omegaconf import OmegaConf
from hydra.utils import to_absolute_path
from hydra.core.hydra_config import HydraConfig

# torch imports
import torch
import torch.multiprocessing as mp

# generic imports
import logging
import os

from watchmal.utils.logging_utils import get_git_version
from watchmal.entrypoints.run import run

log = logging.getLogger(__name__)


@hydra.main(config_path='tutorial/config/watchmal', config_name='resnet_train', version_base="1.3")
def main(config):
    """
    Run model using given config, spawn worker subprocesses as necessary

    Args:
        config  ... hydra config specified in the @hydra.main annotation
    """
    log.info(f"Using the following git version of WatChMaL repository: {get_git_version(os.path.dirname(to_absolute_path(__file__)))}")
    log.info(f"Running with the following config:\n{OmegaConf.to_yaml(config)}")

    global_hydra_config = HydraConfig.get()

    # Seed policy is settled here, before the spawn, so every rank shares the same value.
    # If no seed is given one is generated (and logged); a config may still pin it.
    if config.get("seed", None) is None:
        config.seed = torch.seed()
        log.info(f"No seed provided; generated seed {config.seed}")

    if config.gpu_list is None:
        config.gpu_list = []
    gpu_list = config.gpu_list
    ngpus = len(gpu_list)

    # wandb is optional; imported lazily so a CSV-only run never needs the package.
    if config.get("launch_wandb", False) or ('WANDB_SWEEP_ID' in os.environ):
        import wandb
        wandb_conf = config.get("wandb", None)
        if wandb_conf is None:
            raise SystemExit(
                "\nlaunch_wandb is set (or WANDB_SWEEP_ID is in the environment) but the "
                "config has no `wandb` section to initialise from.\n"
            )
        wandb_init_kwargs = OmegaConf.to_container(wandb_conf, resolve=True)
        wandb_run = wandb.init(**wandb_init_kwargs)
        # A wandb sweep overrides config values; fold them back in.
        from watchmal.utils.build_utils import merge_config
        config = merge_config(config, wandb.config)
        wandb.config.update(OmegaConf.to_container(config))
        # A live wandb.Run holds its own IPC connection to a background service process;
        # that connection doesn't survive being pickled through mp.spawn (spawn starts a
        # genuinely fresh interpreter per worker), so .log() calls in a worker would
        # silently write into a dead, disconnected copy of the run instead of erroring.
        # Pass only picklable identifiers through the spawn boundary; each worker
        # re-attaches to the same run from inside its own process instead (run.py).
        wandb_run_info = {
            "id": wandb_run.id,
            "entity": wandb_init_kwargs.get("entity"),
            "project": wandb_init_kwargs.get("project"),
            "dir": wandb_init_kwargs.get("dir"),
        }
        wandb_run.finish()
        wandb_run = None
    else:
        wandb_run_info = None

    # In-memory (pyg) datasets are built once here so each spawned worker does not reload
    # them; every other dataset (which carries no `kind`) is built inside the engine.
    data_config = config.get("data", None)
    dataset_config = data_config.get("dataset", None) if data_config is not None else None
    dataset_kind = dataset_config.get("kind", "") if dataset_config is not None else ""
    if 'in_memory' in dataset_kind:
        if 'pyg_in_memory' in dataset_kind:
            from watchmal.dataset.graph.data_utils import get_dataset
            dataset = get_dataset(data_config)
        else:
            raise ValueError(f"Unknown in_memory dataset kind: {dataset_kind}")
    else:
        dataset = None

    if ngpus > 1:
        log.info(f"Using DistributedDataParallel on devices: {[f'cuda:{x}' for x in gpu_list]}")
        mp.spawn(run, nprocs=ngpus,
                 args=(gpu_list, dataset, wandb_run_info, config, global_hydra_config))
    else:
        log.info("Single device, not using multiprocessing")
        run(0, gpu_list, dataset, wandb_run_info, config, global_hydra_config)


if __name__ == '__main__':
    main()

"""
ENMA: Foundation Model for Parametric PDEs Forecasting

Encoder training script for learning compressed latent representations of PDE solutions.

This script trains variational autoencoders (VAE) to compress spatio-temporal PDE
solutions into low-dimensional latent representations. Supported encoder architectures:
- Irregular (1D/2D): Custom architecture with perceiver-based tokenization for irregular grids
- Regular (1D/2D): Adapted from video generation models for regular grids

The trained encoders are used as a preprocessing step before training the
autoregressive model (main.py).

Usage:
    python encoding.py [hydra-config-overrides]

Example:
    python encoding.py data=advection model=irregular-1d model.token_dim=4

Authors: Armand Kassai, Lise Le Boudec
"""

import hydra
import torch
import wandb
import os
import torch.multiprocessing

import numpy as np
import enma.utils.mode as mode

from pathlib import Path
from omegaconf import DictConfig, OmegaConf

from enma.utils import count_parameters, get_run_dir, fix_seed, init_wandb, init_distributed_mode
from enma.encoding.init import init_model, init_training

torch.multiprocessing.set_sharing_strategy("file_system")
np.seterr(divide="raise", under="ignore", over="raise", invalid="raise")
torch._dynamo.config.optimize_ddp = False
wandb.require("legacy-service")

@hydra.main(config_path="config/encoding/", config_name="main.yaml")
def main(cfg: DictConfig) -> float:
    """
    Main training function for VAE encoders.

    Args:
        cfg: Hydra configuration object with encoder architecture, dataset,
             optimization settings, and logging configuration.

    Returns:
        best_loss: Best validation loss achieved during training.
    """
    if cfg.wandb.saved_checkpoint:
        checkpoint = torch.load(cfg.wandb.checkpoint_path + cfg.data.dataset_name + '/model/' + cfg.wandb.name + '.pt')
        cfg = checkpoint['cfg']
    else:
        checkpoint = None

    init_distributed_mode(cfg)

    if not cfg.cuda.cpu:
        assert torch.cuda.is_available()
    mode.CUDA = not cfg.cuda.cpu

    cfg.wandb.dir = get_run_dir(cfg)
    if (cfg.cuda.local_rank == 0):
        tags = ((cfg.data.dataset_name,) + (cfg.model.name,) + tuple(cfg.wandb.tags))
        run, name = init_wandb(cfg, tags)
        cfg.wandb.name = name
        if cfg.wandb.dir is not None:
            os.symlink(run.dir.split("/files")[0], cfg.wandb.dir)
        wandb.config.update(OmegaConf.to_container(cfg, resolve=True, throw_on_missing=True))

    model_dir = Path(os.getenv("WANDB_DIR")) / 'enma' / 'vae' / cfg.data.dataset_name / "model"
    os.makedirs(str(model_dir), exist_ok=True)

    fix_seed(cfg.data.seed)

    model = init_model(cfg.model.name, cfg)

    trainer = init_training(cfg.optim.name, model, model_dir, cfg, checkpoint)
    best_loss = trainer.fit()

    if cfg.cuda.multi_gpu:
        torch.distributed.destroy_process_group()

    wandb.finish()
    return best_loss

if __name__ == "__main__":
    main()

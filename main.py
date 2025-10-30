"""
ENMA: Foundation Model for Parametric PDEs Forecasting

Main training script for the autoregressive (AR) model that operates on learned
latent representations from pre-trained VAE encoders.

This script:
1. Loads a pre-trained VAE encoder (Irregular/Regular/AROMA)
2. Trains an autoregressive transformer to predict future latent states
3. Supports multi-GPU distributed training
4. Integrates with Weights & Biases for experiment tracking

Usage:
    python main.py [hydra-config-overrides]

Example:
    python main.py data=advection model.vae_embed_dim=4

Authors: Armand Kassai, Lise Le Boudec
"""

import os
import hydra
import torch
import wandb
import torch.multiprocessing

import numpy as np
import enma.utils.mode as mode

from pathlib import Path
from omegaconf import DictConfig, OmegaConf
from enma.process.build_model import build_model
from enma.process.trainer import TrainerENMA
from enma.utils.mode import init_distributed_mode
from enma.utils.train_utils import fix_seed
from enma.utils.wandb_utils import init_wandb

# Configure multiprocessing and numerical behavior
torch.multiprocessing.set_sharing_strategy("file_system")
np.seterr(divide="raise", under="ignore", over="raise", invalid="raise")
torch._dynamo.config.optimize_ddp = False  # Fix DDP + torch.compile issue
wandb.require("legacy-service")  # Fix GPU logging issues


@hydra.main(config_path="config/process/main/", config_name="main.yaml")
def main(cfg: DictConfig) -> None:
    """
    Main training function for ENMA autoregressive model.

    Args:
        cfg: Hydra configuration object containing:
            - data: Dataset configuration (name, paths, etc.)
            - model: Model architecture parameters
            - optim: Optimization settings (lr, batch size, etc.)
            - cuda: GPU/distributed training settings
            - wandb: Weights & Biases logging configuration

    The function performs the following steps:
        1. Load checkpoint if resuming training
        2. Load pre-trained VAE encoder
        3. Initialize distributed training (if multi-GPU)
        4. Setup Weights & Biases logging
        5. Build AR model and trainer
        6. Train the model
        7. Cleanup distributed processes
    """
    # Load checkpoint if resuming training
    if cfg.wandb.saved_checkpoint:
        checkpoint_path = (
            Path(cfg.wandb.checkpoint_path)
            / cfg.data.dataset_name
            / "model"
            / f"{cfg.wandb.name}.pt"
        )
        checkpoint = torch.load(checkpoint_path)
        cfg = checkpoint["cfg"]
    else:
        checkpoint = None

    # Load pre-trained VAE encoder
    vae_dir = (
        Path(os.getenv("WANDB_DIR"))
        / "enma"
        / "vae"
        / cfg.data.dataset_name
        / "model"
        / cfg.wandb.load_run_name
    )
    tmp = torch.load(vae_dir, weights_only=False)

    # Setup CUDA
    if not cfg.cuda.cpu:
        assert torch.cuda.is_available(), "CUDA not available but cfg.cuda.cpu=False"
    mode.CUDA = not cfg.cuda.cpu

    # Initialize distributed training
    init_distributed_mode(cfg)

    # Initialize Weights & Biases logging
    if cfg.wandb.use_wandb and cfg.cuda.local_rank == 0:
        tags = (
            ("process",)
            + (cfg.data.dataset_name,)
            + (tmp["cfg"].model.name,)
            + (cfg.model.name,)
            + tuple(cfg.wandb.tags)
        )
        run, run_name = init_wandb(cfg, tags)
        cfg.wandb.name = run_name
        if cfg.wandb.dir is not None:
            os.symlink(run.dir.split("/files")[0], cfg.wandb.dir)
        wandb.config.update(OmegaConf.to_container(cfg, resolve=True, throw_on_missing=True))

    # Create model save directory
    model_dir = Path(os.getenv("WANDB_DIR")) / "enma" / "process_ar" / cfg.data.dataset_name / "model"
    os.makedirs(str(model_dir), exist_ok=True)

    # Set random seed for reproducibility
    fix_seed(cfg.data.seed)

    # Build model (VAE + AR transformer)
    modules = build_model(cfg, tmp)

    # Initialize trainer
    trainer = TrainerENMA(modules, cfg, model_dir, checkpoint)

    # Train the model
    _ = trainer.fit()

    # Cleanup
    if cfg.cuda.multi_gpu:
        torch.distributed.destroy_process_group()

    if cfg.wandb.use_wandb:
        wandb.finish()


if __name__ == "__main__":
    main()

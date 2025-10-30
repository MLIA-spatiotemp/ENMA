import time
from typing import Dict, Any, Optional, Tuple
from pathlib import Path

import einops
import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import wandb
from omegaconf import DictConfig
from torch.utils.data import DataLoader
from ppde_generate.data import init_dataloaders

from enma.utils import Trainer, MetricLogger, to_cuda, spt_batch_different_irregular_subsampling, count_parameters

class TrainerIrregular(Trainer):
    """
    Trainer for irregular and regular grid autoencoders in ENMA.

    Handles training and validation of variational autoencoders for PDE solution
    compression. Supports distributed training, mixed precision, and W&B logging.

    Args:
        modules: Dictionary of PyTorch modules to train
        cfg: Hydra configuration object with training hyperparameters
        model_dir: Directory path for saving checkpoints
        checkpoint: Optional checkpoint dict to resume training
    """
    def __init__(
        self,
        modules: Dict[str, nn.Module],
        cfg: DictConfig,
        model_dir: Path,
        checkpoint: Optional[Dict[str, Any]]
    ) -> None:
        super().__init__(modules, cfg, model_dir, checkpoint)
        self.train_logger: MetricLogger = MetricLogger(delimiter="\t")
        self.val_logger: MetricLogger = MetricLogger(delimiter="\t")

        # # distributed
        # if self.cfg.cuda.multi_gpu:
        #     self.local_rank = self.cfg.cuda.local_rank
        #     for k, module in self.modules.items():
        #         if any(p.requires_grad for p in module.parameters()):
        #             self.modules[k] = nn.parallel.DistributedDataParallel(
        #                 module,
        #                 device_ids=[self.cfg.cuda.local_rank],
        #                 output_device=self.cfg.cuda.local_rank,
        #                 broadcast_buffers=True,
        #             )
        #         else:
        #             if self.local_rank == 0:
        #                 print(f"Skipping DDP for frozen module '{k}' (no trainable parameters).")
        # else:
        #     self.local_rank = 0
        
        # # amp
        # if self.cfg.cuda.amp:
        #     self.scaler = torch.amp.GradScaler("cpu" if self.cfg.cuda.cpu else "cuda")

    def log_wandb_epoch(self, epoch: int, step_show: bool, step_show_last: bool) -> None:
        """Log epoch-based metrics to wandb.

        Args:
            epoch: Current epoch number
            step_show: Whether to log validation metrics this epoch
            step_show_last: Whether this is the last epoch
        """
        if self.cfg.wandb.use_wandb and self.local_rank == 0:
            # Create a dictionary for epoch metrics
            epoch_logs = {
                "epoch": epoch,
                "train/mse": self.train_logger.mse_train.global_avg,
                "train/kl": self.train_logger.kl_train.global_avg,
                "train/lr": self.optimizer.param_groups[0]['lr']
            }

            # Add validation metrics if they exist
            if True in (step_show, step_show_last):
                epoch_logs.update({
                    "eval/mse": self.val_logger.mse_val.global_avg,
                    "eval/kl": self.val_logger.kl_val.global_avg,
                })

            # Log to wandb
            wandb.log(epoch_logs, step=epoch)

    def preprocess_data(
        self,
        batch: Dict[str, torch.Tensor],
        train: bool = True
    ) -> Dict[str, torch.Tensor]:
        """
        Prepare data for training/evaluation.

        Preprocesses PDE states and coordinates for autoencoder training.

        Args:
            batch: Dictionary containing 'states', 'grid' tensors from dataloader
            train: If True, apply irregular subsampling; if False, regular evaluation

        Returns:
            Dictionary with 'states_in', 'coords_in', 'states_out', 'coords_out'
        """
        if self.cfg.data.dataset_name == 'active_matter':
            states = einops.rearrange(batch['input_fields'], 'B T ... C -> B C ... T')
            coords = einops.rearrange(
                batch["space_grid"].unsqueeze(-2).repeat(1, 15, 1, 1, 1),
                'B T ... C -> B C ... T'
            )
        else:
            states = batch['states']
            coords = batch['grid']

        states, coords = to_cuda(states, coords)

        # Rearrange for encoder: B C ... T -> B T (...) C
        states = einops.rearrange(states, 'B C ... T -> B T (...) C')
        coords = einops.rearrange(coords, 'B C ... T -> B T (...) C')

        # Apply irregular subsampling if configured
        if self.cfg.optim.irr and train:
            states_in, coords_in, states_out, coords_out = spt_batch_different_irregular_subsampling(states, coords)
        else:
            states_in, coords_in, states_out, coords_out = states, coords, states, coords

        # For AROMA model, flatten batch and time dimensions
        if self.cfg.model.name == 'aroma' and not train:
            states_in = states_in.flatten(0, 1)
            coords_in = coords_in.flatten(0, 1)
            coords_out = coords_out.flatten(0, 1)
            states_out = states_out.flatten(0, 1)

        return {
            "states_in": states_in,
            "coords_in": coords_in,
            "states_out": states_out,
            "coords_out": coords_out,
        }

    def train_one_epoch(self, loader: DataLoader) -> Tuple[float, torch.Tensor]:
        """Train for one epoch.

        Args:
            loader: Training dataloader
            model: Model to train
            opt: Optimizer

        Returns:
            Tuple of (mse_loss, kl_loss) for the last batch
        """
        model = self.modules['model']
        model.train()

        for _idbatch, batch in enumerate(loader):
            self.step += 1

            # Preprocess data
            model_input = self.preprocess_data(batch, train=True)
            n_samples = model_input["states_in"].shape[0]

            with torch.amp.autocast("cpu" if self.cfg.cuda.cpu else "cuda", enabled=bool(self.cfg.cuda.amp), dtype=torch.bfloat16):
                out, kl_loss = model(model_input["states_in"], model_input["coords_in"], model_input["coords_out"])
                mse = self.loss(out, model_input["states_out"])

            loss = mse + self.cfg.optim.kl_weight * kl_loss
            self.optimize(self.step, loss)

            self.train_logger.update(mse_train=mse, n=n_samples)
            self.train_logger.update(kl_train=kl_loss, n=n_samples)

        return mse.item(), kl_loss
    
    def validate(self, loader: DataLoader) -> Tuple[float, torch.Tensor]:
        """Validate the model.

        Args:
            loader: Validation dataloader
            model: Model to validate

        Returns:
            Tuple of (mse_loss, kl_loss) for the last batch
        """
        model = self.modules['model']
        model.eval()

        with torch.no_grad():
            for batch in loader:
                # Preprocess data
                model_input = self.preprocess_data(batch, train=False)
                n_samples = model_input["states_in"].shape[0]

                out, kl_loss = model(model_input["states_in"], model_input["coords_in"], model_input["coords_out"])
                mse = self.loss(out, model_input["states_out"])

                self.val_logger.update(mse_val=mse, n=n_samples)
                self.val_logger.update(kl_val=kl_loss, n=n_samples)

        return mse.item(), kl_loss

    def fit(self) -> float:
        """Main training loop.

        Args:
            train_loader: Training dataloader
            val_loader: Validation dataloader
            model: Dictionary containing model modules

        Returns:
            Best validation loss achieved
        """
        train_loader, val_loader, _ = init_dataloaders(self.cfg)
        ntrain: int = len(train_loader.dataset)
        ntest: int = len(val_loader.dataset)

        self.verify_distributed(train_loader)

        
        train_sampler = None
        if hasattr(train_loader, 'sampler') and isinstance(train_loader.sampler, torch.utils.data.distributed.DistributedSampler):
            train_sampler = train_loader.sampler

        # get model
        model = self.modules['model']

        if (self.cfg.cuda.local_rank == 0):
            print("ntrain, nval : ", ntrain, ntest)
            print("dataset_name : ", self.cfg.data.dataset_name)
            print(f"n_params VAE: {count_parameters(model)}")
            print("train.dataset[0]['states'].shape : ", train_loader.dataset[0]['states'].shape)

        ema_params = None
        self.optimizer = self.get_optimizer(model)
        self.scheduler_lr = self.get_lr_scheduler(len(train_loader), self.optimizer)
        self.warmup = self.get_lr_warmup(self.optimizer)
        self.load_from_checkpoint(model)

        self.step = 0
        for epoch in range(self.epoch_start, self.cfg.optim.epochs):
            step_show = epoch % 100 == 0
            step_show_last = epoch == self.cfg.optim.epochs - 1

            if train_sampler is not None:
                train_sampler.set_epoch(epoch)

            mse_train, kl_train = self.train_one_epoch(train_loader)
            self.train_logger.synchronize_between_processes()

            self.save_model(self.train_logger.mse_train.global_avg, epoch, model, ema_params)
            if not self.cfg.wandb.activate and self.local_rank == 0:
                print(f'mse_train: {mse_train} - kl_train: {kl_train}')

            if True in (step_show, step_show_last):
                mse_val, kl_val = self.validate(val_loader)

                self.val_logger.synchronize_between_processes()
                if self.local_rank == 0:
                    print(f'mse_val: {mse_val} - kl_val: {kl_val}')

            if self.cfg.wandb.activate:
                self.log_wandb_epoch(epoch, step_show, step_show_last)
            self.train_logger.reset()
            self.val_logger.reset()

        return self.best_loss


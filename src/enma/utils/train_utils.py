import copy
import einops
import torch

import numpy as np
import torch.nn as nn
import torch.distributed as dist
import pytorch_warmup as warmup

from pathlib import Path
from typing import Dict, Any, Optional
from omegaconf import DictConfig
from torch.nn.utils import clip_grad_norm_
from torch.optim.lr_scheduler import CosineAnnealingLR

def drop_values(x: torch.Tensor, ratio: float) -> torch.Tensor:
    """Drop random values from tensor using Bernoulli distribution.

    Args:
        x: Input tensor
        ratio: Probability of dropping each value

    Returns:
        Tensor with randomly dropped values
    """
    mask = torch.bernoulli(torch.ones_like(x) * (1 - ratio)).to(x.device)
    return x * mask

def fix_seed(seed: int) -> None:
    """Fix random seeds for reproducibility.

    Args:
        seed: Random seed value
    """
    torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.deterministic = True
    torch.cuda.manual_seed_all(seed)
    torch.manual_seed(seed)
    np.random.seed(seed)

class RelativeL2(nn.Module):
    """Relative L2 loss metric."""

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """Compute relative L2 error.

        Args:
            x: Predicted tensor
            y: Ground truth tensor

        Returns:
            Relative L2 error averaged over batch
        """
        x = einops.rearrange(x, "b ... -> b (...)")
        y = einops.rearrange(y, "b ... -> b (...)")
        diff_norms = torch.linalg.norm(x - y, ord=2, dim=-1)
        y_norms = torch.linalg.norm(y, ord=2, dim=-1)
        return (diff_norms / (y_norms + 1e-6)).mean()

class Trainer(object):
    """Base trainer class for ENMA models."""

    def __init__(
        self,
        modules: Dict[str, nn.Module],
        cfg: DictConfig,
        model_dir: Path,
        checkpoint: Optional[Dict[str, Any]]
    ) -> None:
        """Initialize trainer.

        Args:
            modules: Dictionary of PyTorch modules to train
            cfg: Hydra configuration object
            model_dir: Directory path for saving checkpoints
            checkpoint: Optional checkpoint dictionary to resume training
        """
        self.model_dir: Path = model_dir
        self.checkpoint: Optional[Dict[str, Any]] = checkpoint
        self.loss: RelativeL2 = RelativeL2()
        self.modules: Dict[str, nn.Module] = modules
        self.cfg: DictConfig = cfg
        self.epoch_start: int = 0

        # distributed
        if self.cfg.cuda.multi_gpu:
            self.local_rank = self.cfg.cuda.local_rank
            for k, module in self.modules.items():
                if module is not None:
                    if any(p.requires_grad for p in module.parameters()):
                        self.modules[k] = nn.parallel.DistributedDataParallel(
                            module,
                            device_ids=[self.cfg.cuda.local_rank],
                            output_device=self.cfg.cuda.local_rank,
                            broadcast_buffers=True,
                        )
                    else:
                        if self.local_rank == 0:
                            print(f"Skipping DDP for frozen module '{k}' (no trainable parameters).")
        else:
            self.local_rank = 0
        
        # amp
        if self.cfg.cuda.amp:
            self.scaler = torch.amp.GradScaler("cpu" if self.cfg.cuda.cpu else "cuda")

    def get_optimizer(self, network):
        if self.cfg.optim.method=="AdamW":
            return torch.optim.AdamW(network.parameters(),lr=self.cfg.optim.lr, betas = (self.cfg.optim.beta1, self.cfg.optim.beta2), weight_decay=self.cfg.optim.weight_decay)
        elif self.cfg.optim.method=="Adam":
            return torch.optim.Adam(network.parameters(),lr=self.cfg.optim.lr)
        elif self.cfg.optim.method=="SGD":
            return torch.optim.SGD(network.parameters(),lr=self.cfg.optim.lr)
        else:
            raise ValueError("Optimizer '{}' not supported".format(self.cfg.optim.method))

    def get_lr_scheduler(self, num_bs, optimizer):
        if self.cfg.optim.lr_scheduler == 'cosine':
            return CosineAnnealingLR(optimizer, T_max= self.cfg.optim.epochs * num_bs // self.cfg.optim.accumulate_gradients, eta_min=self.cfg.optim.lr_min)
        elif self.cfg.optim.lr_scheduler == 'steplr':
            return torch.optim.lr_scheduler.StepLR(optimizer, 10, gamma=0.5)
        elif self.cfg.optim.lr_scheduler == 'plateau':
            return torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.75,
                                                                patience=10, cooldown=0, eps=1e-08, verbose=False,)
        elif self.cfg.optim.lr_scheduler == 'exp':
            return torch.optim.lr_scheduler.ExponentialLR(optimizer, 0.995)
        else:
            print(f'LR scheduler {self.cfg.optim.lr_scheduler} not implemented. No scheduler used. ')
            return None

    def get_lr_warmup(self, optimizer):
        if self.cfg.optim.warmup == 'linear': 
            return warmup.LinearWarmup(optimizer, self.cfg.optim.warmup_steps)
        elif self.cfg.optim.warmup == 'exp':
            return warmup.ExponentialWarmup(optimizer, self.cfg.optim.warmup_steps)
        else:
            print(f'LR warmup {self.cfg.optim.warmup} not implemented. No warmup used.')
            return None

    def verify_distributed(self, train_loader):
        """Verify distributed training setup by logging rank, world size, and a property of the first batch."""
        if self.cfg.cuda.multi_gpu:
            rank = dist.get_rank()
            world_size = dist.get_world_size()
            print(f"Distributed training active. Process {rank} out of {world_size} on GPU {self.cfg.cuda.local_rank}.")
        else:
            print("Running in single-GPU mode.")

        # Get a single batch from the train_loader
        try:
            batch = next(iter(train_loader))
            # Assume the batch dictionary has a key 'states' (a tensor); log its sum
            states_sum = batch['states'].sum().item()
            print(f"Process {self.local_rank}: Sum of 'states' in first batch: {states_sum}")
        except Exception as e:
            print("Error in verifying distributed data: ", e)

    def load_from_checkpoint(self, model):
        # load model from checkpoint
        if self.cfg.wandb.saved_checkpoint:
            model.load_state_dict(self.checkpoint['model'])
            self.optimizer.load_state_dict(self.checkpoint['opt'])
            self.scheduler_lr.load_state_dict(self.checkpoint['scheduler'])
            self.step_start = self.checkpoint['step']
            self.best_loss = self.checkpoint['loss']
        else:
            self.step_start = 0
            self.best_loss = np.inf

    def save_model(self, mse_train, step, model, ema_parameters):
        if mse_train < self.best_loss:
            self.best_loss = mse_train
            torch.save(
                {
                    "scheduler": self.scheduler_lr.state_dict(),
                    "cfg": self.cfg,
                    "step": step,
                    "model": model.state_dict(),
                    "ema_parameters": ema_parameters,
                    "opt": self.optimizer.state_dict(),
                    "loss": self.best_loss,
                },
                f"{self.model_dir}/{self.cfg.wandb.name}.pt",
            )

    def update_ema(self, target_params, source_params, rate=0.99):
        """
        Update target parameters to be closer to those of source parameters using
        an exponential moving average.

        :param target self.cfg: the target parameter sequence.
        :param source self.cfg: the source parameter sequence.
        :param rate: the EMA rate (closer to 1 means slower).
        """
        for targ, src in zip(target_params, source_params):
            targ.detach().mul_(rate).add_(src, alpha=1 - rate)
    
    def load_ema_model(self, model, ema_params):
        if self.cfg.optim.use_ema:
            if self.cfg.cuda.multi_gpu:
                self.original_state = copy.deepcopy(model.module.state_dict())
                ema_state = dict(zip(model.module.state_dict().keys(), ema_params))
                model.module.load_state_dict(ema_state)
            else:
                self.original_state = copy.deepcopy(model.state_dict())
                ema_state = dict(zip(model.state_dict().keys(), ema_params))
                model.load_state_dict(ema_state)
            

    def _update_lr_scheduler(self):
        """Helper method to update learning rate with warmup"""
        if self.scheduler_lr is not None:
            if self.warmup is not None:
                with self.warmup.dampening():
                    self.scheduler_lr.step()
            else:
                self.scheduler_lr.step()

    def optimize(self, step, loss):
        """
        Optimize.
        """
        # optimizer
        optimizer = self.optimizer

        if self.cfg.optim.accumulate_gradients > 1:
            loss = loss / self.cfg.optim.accumulate_gradients

        # regular optimization
        if not self.cfg.cuda.amp:
            loss.backward()
            if (step + 1) % self.cfg.optim.accumulate_gradients == 0:
                if self.cfg.optim.clip_grad_norm > 0:
                    grad_norm = clip_grad_norm_(self.modules['model'].parameters(), self.cfg.optim.clip_grad_norm)
                optimizer.step()
                self._update_lr_scheduler()
                optimizer.zero_grad()
        # AMP optimization
        else:
            self.scaler.scale(loss).backward()
            if (step + 1) % self.cfg.optim.accumulate_gradients == 0:
                if self.cfg.optim.clip_grad_norm > 0:
                    self.scaler.unscale_(optimizer)
                    grad_norm = clip_grad_norm_(self.modules['model'].parameters(), self.cfg.optim.clip_grad_norm)
                self.scaler.step(optimizer)
                self.scaler.update()
                self._update_lr_scheduler()
                optimizer.zero_grad()
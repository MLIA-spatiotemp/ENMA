import copy
import math
from typing import Dict, Any, Optional, Tuple
from pathlib import Path

import einops
import torch
import wandb
from torch import nn
from torch.utils.data import DataLoader
from omegaconf import DictConfig

from ppde_generate.data import init_dataloaders

from enma.utils.metric_utils import count_parameters, MetricLogger
from enma.utils.mode import to_cuda
from enma.utils.train_utils import RelativeL2, Trainer

class TrainerENMA(Trainer):
    """
    Trainer for ENMA autoregressive model.

    Handles training and validation of the ENMA transformer model that predicts
    future latent states of PDE solutions.

    Args:
        modules: Dictionary containing 'vae' and 'model' PyTorch modules
        cfg: Hydra configuration object
        model_dir: Directory path for saving checkpoints
        checkpoint: Optional checkpoint dictionary to resume training
    """
    def __init__(
        self,
        modules: Dict[str, nn.Module],
        cfg: DictConfig,
        model_dir: Path,
        checkpoint: Optional[Dict[str, Any]]
    ) -> None:
        super().__init__(modules, cfg, model_dir, checkpoint)

        self.model_dir: Path = model_dir
        self.checkpoint: Optional[Dict[str, Any]] = checkpoint
        self.loss: RelativeL2 = RelativeL2()
        self.modules: Dict[str, nn.Module] = modules
        self.cfg: DictConfig = cfg
        self.train_logger: MetricLogger = MetricLogger(delimiter="\t")
        self.val_logger: MetricLogger = MetricLogger(delimiter="\t")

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
                "train/code_l2_epoch": self.train_logger.code_train_l2.global_avg,
                "train/lr": self.optimizer.param_groups[0]["lr"],
            }

            # Add validation metrics if they exist
            if True in (step_show, step_show_last):
                epoch_logs.update(
                    {
                        "eval/pred_l2_1st": self.val_logger.pred_val_l2_1st.global_avg,
                        "eval/pred_l2_half": self.val_logger.pred_val_l2_half.global_avg,
                        "eval/pred_l2": self.val_logger.pred_val_l2.global_avg,
                    }
                )
            
            # Log to wandb
            wandb.log(epoch_logs, step=epoch)

    def preprocess_data(
        self,
        batch: Dict[str, torch.Tensor],
        vae: nn.Module,
        train: bool = True
    ) -> Dict[str, torch.Tensor]:
        """
        Prepare data for training/evaluation.

        Encodes PDE states into latent space using VAE, prepares input/output splits.

        Args:
            batch: Dictionary containing 'states', 'grid', 't' tensors from dataloader
            vae: Pre-trained VAE encoder module
            train: If True, use full sequence; if False, split into input/output

        Returns:
            Dictionary with 'gd_truth_z', 'gd_truth_states', 'z', 't', 'input_len'
        """

        states = batch["states"]
        coords = batch["grid"]
        t = batch["t"]

        B, C, *spatial_dims, T = states.shape

        if train is False:
            time_compressor = self.modules["vae"].model.compressor.time_downsample_factor
            t = torch.linspace(0, 1, math.ceil(T / time_compressor)).unsqueeze(0)
            input_len = math.ceil(self.cfg.data.input_len_test / time_compressor) 
        else:
            input_len = 0

        states, coords, t = to_cuda(states, coords, t)

        gd_truth_states = states if train else states[..., self.cfg.data.input_len_test:]
        states = states if train else states[..., :self.cfg.data.input_len_test]

        with torch.inference_mode():
            states = einops.rearrange(states, 'B C ... T -> B T (...) C')
            coords = einops.rearrange(coords, 'B C ... T -> B T (...) C')
            z = vae.encode(states, coords)
        
        if (self.cfg.data.icl_train and train):
            context_state = batch['ctx_states']
            context_coords = batch['ctx_grid']
            
            num_context = context_state.shape[1]
            context_state, context_coords = to_cuda(context_state, context_coords)
            context_state = einops.rearrange(context_state, 'B n C ... T -> (B n) T (...) C')
            context_coords = einops.rearrange(context_coords, 'B n C ... T -> (B n) T (...) C')
            with torch.inference_mode():
                context = vae.encode(context_state, context_coords)
                context = einops.rearrange(context, '(B n) T ... C -> B n T ... C', B = B, n = num_context)
            z = torch.cat([context.flatten(1, 2), z], dim=1)

        if not train:
            gd_truth_z = z[:, input_len:]
            z = z[:, :input_len]
        else:
            gd_truth_z = z

        return {
            "gd_truth_z": gd_truth_z,
            "gd_truth_states": gd_truth_states,
            "z": z,
            "t": t,
            "input_len": input_len,
        }

    @torch.inference_mode()
    def postprocess_data(
        self,
        z: torch.Tensor,
        coords: torch.Tensor,
        vae: nn.Module
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Decode latent representations back to physical space.

        Args:
            z: Latent tensor of shape (B, T, ...)
            coords: Spatial coordinates tensor
            vae: Pre-trained VAE decoder module

        Returns:
            Tuple of (decoded_states, latent_codes) for evaluation
        """
        B = z.shape[0]
        coords = einops.rearrange(coords, 'B C ... T -> B T (...) C')
        states = vae.decode(z, coords)
        states = einops.rearrange(states, 'B T ... C -> B C ... T', B=B)
        return states[..., self.cfg.data.input_len_test:]

    def iter(self, step: int, batch: Dict[str, torch.Tensor]) -> float:
        """
        Single training iteration.

        Args:
            step: Current training step number
            batch: Batch of data from dataloader

        Returns:
            Loss value for this iteration
        """
        vae, model = self.modules["vae"], self.modules["model"]
        model_input: Dict[str, torch.Tensor] = self.preprocess_data(batch, vae)

        with torch.amp.autocast("cpu" if self.cfg.cuda.cpu else "cuda", enabled=bool(self.cfg.cuda.amp), dtype=torch.bfloat16):
            loss: torch.Tensor = model("fwd", **model_input)

        self.optimize(step, loss)
        return loss.item()

    @torch.inference_mode()
    def eval(self, loader: DataLoader, ema_params: Optional[Any]) -> None:
        """
        Evaluate the model on validation set.

        Args:
            loader: Validation dataloader
            ema_params: Exponential moving average parameters (optional)
        """
        vae, model = self.modules["vae"], self.modules["model"]
        model.eval()
        self.load_ema_model(model, ema_params)

        for _, batch in enumerate(loader):
            model_input = self.preprocess_data(batch, vae, train = False)
            n_samples, T = model_input['gd_truth_states'].shape[0], model_input['gd_truth_states'].shape[-1]

            z_pred = model("generate", **model_input)
            eval_coords = batch["grid"]
            states_pred = self.postprocess_data(z_pred, eval_coords, vae)
            pred_val_l2_1st = self.loss(states_pred[..., :1], model_input['gd_truth_states'][..., :1]).item()
            pred_val_l2_half = self.loss(states_pred[..., :T//2], model_input['gd_truth_states'][..., :T//2]).item()
            pred_val_l2 = self.loss(states_pred, model_input['gd_truth_states']).item()
            self.val_logger.update(
                pred_val_l2_1st=pred_val_l2_1st, pred_val_l2_half=pred_val_l2_half, pred_val_l2=pred_val_l2,
                n=n_samples)

        # Synchronize metrics across processes
        self.val_logger.synchronize_between_processes()

        if self.cfg.optim.use_ema:
                model.load_state_dict(self.original_state)
        return

    def fit(self) -> float:
        """
        Main training loop for ENMA model.

        Returns:
            Best validation loss achieved during training
        """
        # get data
        train_loader, val_loader, _ = init_dataloaders(self.cfg)
        ntrain: int = len(train_loader.dataset)
        ntest: int = len(val_loader.dataset)
        
        self.verify_distributed(train_loader)

        train_sampler = None
        if hasattr(train_loader, 'sampler') and isinstance(train_loader.sampler, torch.utils.data.distributed.DistributedSampler):
            train_sampler = train_loader.sampler

        # get model
        model = self.modules['model']

        if self.local_rank == 0:
            print("ntrain, nval : ", ntrain, ntest)
            print("dataset_name : ", self.cfg.data.dataset_name)
            print(f"n_params forecaster: {count_parameters(model)}")
            print("train.dataset[0]['states'].shape : ", train_loader.dataset[0]['states'].shape)
        
        ema_params = None
        if self.cfg.optim.use_ema:
            ema_params = copy.deepcopy(list(model.parameters()))
        
        self.optimizer = self.get_optimizer(model)
        self.scheduler_lr = self.get_lr_scheduler(len(train_loader), self.optimizer)
        self.warmup = self.get_lr_warmup(self.optimizer)
        self.load_from_checkpoint(model)

        if self.local_rank == 0:
            print("Training from scratch")
        
        step = 0
        for epoch in range(self.cfg.optim.epochs):
            model.train()
            step_show = epoch % 100 == 0
            step_show_last = epoch == self.cfg.optim.epochs - 1

            if train_sampler is not None:
                train_sampler.set_epoch(epoch)
            
            for batch in train_loader:
                n_samples = batch['input_fields'].shape[0] if self.cfg.data.dataset_name == "active_matter" else batch['states'].shape[0]
                self.train_logger.update(code_train_l2=self.iter(step, batch), n=n_samples)

                if self.cfg.optim.use_ema:
                    self.update_ema(ema_params, list(model.parameters()), rate=self.cfg.optim.ema_rate)
                step += 1

            # Synchronize training metrics across processes at the end of epoch
            self.train_logger.synchronize_between_processes()
            self.save_model(self.train_logger.code_train_l2.global_avg, epoch, model, ema_params)

            if True in (step_show, step_show_last):
                self.eval(val_loader, ema_params)
            
            self.log_wandb_epoch(epoch, step_show, step_show_last)
            self.train_logger.reset()
            self.val_logger.reset()
        return self.best_loss

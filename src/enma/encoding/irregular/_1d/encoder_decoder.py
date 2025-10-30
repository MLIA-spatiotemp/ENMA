import torch
import torch.nn as nn
from einops import rearrange

from enma.encoding.abstract import AutoEncoder
from enma.encoding.irregular._1d.compressor import RegularEncoderDecoder1D
from enma.encoding.irregular._1d.interpolator import Interpolator

@torch.compile
class IrregularEncoderDecoder1D(AutoEncoder):
    """
    1D Irregular Grid Variational Autoencoder for PDE Solutions.

    This encoder handles PDE solutions defined on irregular (non-uniform) spatial grids.
    It uses a two-stage architecture:
    1. Perceiver-based tokenization: Maps irregular grid points to regular tokens
    2. Regular VAE compression: Compresses regular tokens to latent space

    This architecture enables efficient representation learning for PDE solutions
    on adaptive or unstructured meshes.

    Args:
        cfg: Configuration object with encoder hyperparameters
    """
    def __init__(self, cfg):
        super().__init__(cfg)
        self.cfg = cfg

        # Propagate shared image size and channel dim between modules
        cfg.model.tokenizer.inner_image_size = cfg.model.inner_image_size
        cfg.model.compressor.inner_image_size = cfg.model.inner_image_size
        cfg.model.compressor.channels = cfg.model.tokenizer.hidden_dim
        cfg.model.compressor.token_dim = cfg.model.token_dim

        # Build modules
        self.to_grid = Interpolator(cfg.model.tokenizer)
        self.compressor = RegularEncoderDecoder1D(cfg.model.compressor)
        self.token_dim = cfg.model.token_dim

        # One-time debug flags
        self._shown = {"input": True, "grid": True, "token": True, "decoded": True, "output": True}

    def encode(self, u: torch.Tensor, coords: torch.Tensor) -> torch.Tensor:
        """Encode irregular grid data to latent space.

        Args:
            u: Input tensor of shape (B, T, X, C)
            coords: Spatial coordinates tensor

        Returns:
            Latent tensor representation
        """
        B, T, X, C = u.shape

        if self._shown["input"] and self.cfg.cuda.local_rank == 0:
            print(f"[DEBUG] input.shape: {u.shape}")
            self._shown["input"] = False

        u = rearrange(u, "B T X C -> (B T) X C")
        coords = rearrange(coords, "B T X C -> (B T) X C")

        token = self.to_grid.encode(u, coords)

        if self._shown["grid"] and self.cfg.cuda.local_rank == 0:
            print(f"[DEBUG] inner grid.shape: {token.shape}")
            self._shown["grid"] = False

        token = rearrange(token, "(B T) X C -> B T X C", B=B)
        token = self.compressor.encode(token)

        if self._shown["token"] and self.cfg.cuda.local_rank == 0:
            print(f"[DEBUG] token.shape: {token.shape}")
            self._shown["token"] = False

        return token

    def decode(self, token: torch.Tensor, new_coords: torch.Tensor) -> torch.Tensor:
        """Decode latent tokens back to irregular grid.

        Args:
            token: Latent tensor of shape (B, T, X, C)
            new_coords: Target spatial coordinates

        Returns:
            Decoded tensor on irregular grid
        """
        B, T, X, C = new_coords.shape
        desired_nb_frame: int = T

        u = self.compressor.decode(token, desired_nb_frame=desired_nb_frame)

        if self._shown["decoded"] and self.cfg.cuda.local_rank == 0:
            print(f"[DEBUG] decoded shape: {u.shape}")
            self._shown["decoded"] = False

        u = rearrange(u, "B T X C -> (B T) X C")
        new_coords = rearrange(new_coords, "B T X C -> (B T) X C")

        u = self.to_grid.decode(u, new_coords)

        if self._shown["output"] and self.cfg.cuda.local_rank == 0:
            print(f"[DEBUG] output.shape: {u.shape}")
            self._shown["output"] = False

        return rearrange(u, "(B T) X C -> B T X C", B=B)
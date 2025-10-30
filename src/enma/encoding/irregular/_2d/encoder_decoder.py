import torch
import torch.nn as nn
import einops
from math import sqrt

from enma.encoding.abstract import AutoEncoder
from enma.encoding.irregular._2d.compressor import RegularEncoderDecoder2D
from enma.encoding.irregular._2d.interpolator import Interpolator

@torch.compile
class IrregularEncoderDecoder2D(AutoEncoder):
    """
    2D Irregular Grid Variational Autoencoder for PDE Solutions.

    This encoder handles 2D PDE solutions defined on irregular (non-uniform) spatial grids.
    It uses a two-stage architecture:
    1. Perceiver-based tokenization: Maps irregular grid points to regular 2D tokens
    2. Regular VAE compression: Compresses regular tokens to latent space

    This architecture enables efficient representation learning for 2D PDE solutions
    on adaptive or unstructured meshes, such as those arising from finite element methods.

    Args:
        cfg: Configuration object with encoder hyperparameters
    """
    def __init__(self, cfg):
        super().__init__(cfg)

        self.cfg = cfg
        cfg.model.tokenizer.inner_image_size = cfg.model.inner_image_size
        cfg.model.compressor.inner_image_size = cfg.model.inner_image_size
        cfg.model.compressor.channels = cfg.model.tokenizer.hidden_dim
        cfg.model.compressor.token_dim = cfg.model.token_dim
        cfg.model.tokenizer.flattened_inner_image_size = cfg.model.inner_image_size[0] * cfg.model.inner_image_size[1]

        self.to_grid = Interpolator(cfg.model.tokenizer)
        self.compressor = RegularEncoderDecoder2D(cfg.model.compressor)

        self.token_dim = self.cfg.model.token_dim

        self.in_show = True
        self.grid_show = True
        self.token_show = True
        self.rec_grid_show = True
        self.out_show = True
        
    def encode(self, u: torch.Tensor, coords: torch.Tensor) -> torch.Tensor:
        """Encode 2D irregular grid data to latent space.

        Args:
            u: Input tensor of shape (B, T, X, C)
            coords: Spatial coordinates tensor

        Returns:
            Latent tensor representation
        """
        b, t, x, c = u.shape
        u = einops.rearrange(u, 'B T X C -> (B T) X C')
        coords = einops.rearrange(coords, 'B T X C -> (B T) X C')
        if self.in_show:
            print("input.shape: ", u.shape)
            self.in_show = False

        token = self.to_grid.encode(u, coords)
        if self.grid_show:
            print("inner grid.shape: ", token.shape)
            self.grid_show = False

        token = einops.rearrange(token, '(B T) X Y C -> B T X Y C', B=b)
        token = self.compressor.encode(token)

        if self.token_show:
            print("token.shape: ", token.shape)
            self.token_show = False
        return token

    def decode(self, token: torch.Tensor, new_coords: torch.Tensor) -> torch.Tensor:
        """Decode latent tokens back to 2D irregular grid.

        Args:
            token: Latent tensor of shape (B, T, X, Y, C)
            new_coords: Target spatial coordinates

        Returns:
            Decoded tensor on irregular grid
        """
        B, T, X, C = new_coords.shape
        desired_nb_frame: int = T
        u = self.compressor.decode(token, desired_nb_frame=desired_nb_frame)
        if self.rec_grid_show:
            print("u.shape: ", u.shape)
            self.rec_grid_show = False
        u = einops.rearrange(u, 'B T X Y C -> (B T) X Y C')
        new_coords = einops.rearrange(new_coords, 'B T X C -> (B T) X C')
        u = self.to_grid.decode(u, new_coords)
        if self.out_show:
            print("output.shape: ", u.shape)
            self.out_show = False
        return einops.rearrange(u, '(B T) X C -> B T X C', B=B)
import torch
import torch.nn as nn
from torch import Tensor
from einops import rearrange

from enma.encoding.abstract import AutoEncoder
from enma.encoding.irregular._2d.convlayer import (
    CausalConv3d, SpatialDownsample2x2d, SpatialUpsample2x2d,
    TimeDownsample2x, TimeUpsample2x, ResidualUnit, ResidualUnitDiffChan
)
from enma.encoding.irregular.utils import cast_list, safe_get_index, default, pad_at_dim


class _RegularCompressor2D(AutoEncoder):
    """Internal compressor implementation for 2D regular grids."""

    def __init__(self, cfg):
        super().__init__(cfg)
        self.cfg = cfg

        ncompress_x = cfg.layers.count("compress_space")

        self.num_token = (
            cfg.image_size[0] // 2**ncompress_x,
            cfg.image_size[1] // 2**ncompress_x
        )
        self.token_dim = cfg.token_dim

        self.conv_in = CausalConv3d(
            cfg.channels, cfg.init_dim,
            cfg.input_conv_kernel_size, pad_mode=cfg.pad_mode
        )
        self.conv_out = CausalConv3d(
            cfg.init_dim, cfg.channels,
            cfg.output_conv_kernel_size, pad_mode=cfg.pad_mode
        )

        self.encoder_layers = nn.ModuleList()
        self.decoder_layers = nn.ModuleList()

        dim = dim_out = cfg.init_dim
        time_downsample_factor = 1

        for layer_def in cfg.layers:
            layer_type, *layer_params = cast_list(layer_def)
            if layer_type == "residual":
                encoder_layer = ResidualUnit(dim, cfg.residual_conv_kernel_size, num_groups=cfg.num_groups, pad_mode=cfg.pad_mode)
                decoder_layer = ResidualUnit(dim, cfg.residual_conv_kernel_size, num_groups=cfg.num_groups, pad_mode=cfg.pad_mode)

            elif layer_type == "residual_c":
                dim_out = min(default(safe_get_index(layer_params, 0), dim * 2), cfg.max_dim)
                encoder_layer = ResidualUnitDiffChan(dim, dim_out, cfg.residual_conv_kernel_size, num_groups=cfg.num_groups, pad_mode=cfg.pad_mode)
                decoder_layer = ResidualUnitDiffChan(dim_out, dim, cfg.residual_conv_kernel_size, num_groups=cfg.num_groups, pad_mode=cfg.pad_mode)

            elif layer_type == "compress_space_c":
                encoder_layer = SpatialDownsample2x2d(dim, dim)
                decoder_layer = SpatialUpsample2x2d(dim, dim)

            elif layer_type == "compress_time_c":
                encoder_layer = TimeDownsample2x(dim, dim)
                decoder_layer = TimeUpsample2x(dim, dim)
                time_downsample_factor *= 2

            elif layer_type == "compress_space":
                dim_out = min(default(safe_get_index(layer_params, 0), dim * 2), cfg.max_dim)
                encoder_layer = SpatialDownsample2x2d(dim, dim_out)
                decoder_layer = SpatialUpsample2x2d(dim_out, dim)

            elif layer_type == "compress_time":
                dim_out = min(default(safe_get_index(layer_params, 0), dim * 2), cfg.max_dim)
                encoder_layer = TimeDownsample2x(dim, dim_out)
                decoder_layer = TimeUpsample2x(dim_out, dim)
                time_downsample_factor *= 2
            else:
                raise ValueError(f"Unknown layer type '{layer_type}'")

            self.encoder_layers.append(encoder_layer)
            self.decoder_layers.insert(0, decoder_layer)
            dim = dim_out

        # Final encoder and decoder bottleneck layers
        self.encoder_layers.append(ResidualUnitDiffChan(dim, cfg.token_dim, cfg.residual_conv_kernel_size, cfg.num_groups, cfg.pad_mode))
        self.decoder_layers.insert(0, ResidualUnitDiffChan(cfg.token_dim, dim, cfg.residual_conv_kernel_size, 0, cfg.pad_mode))

        self.time_downsample_factor = time_downsample_factor
        self.time_padding = time_downsample_factor - 1

    @property
    def device(self):
        return self.conv_in.weight.device

    def encode(self, video: Tensor, cond: Tensor | None = None, video_contains_first_frame=True):
        video = rearrange(video, 'B T X Y C -> B C T X Y')
        video = self.conv_in(video)

        for layer in self.encoder_layers:
            video = layer(video)

        return rearrange(video, 'B C T X Y -> B T X Y C')

    def decode(self, token: Tensor, cond: Tensor | None = None, video_contains_first_frame=True, derised_nb_frame=1):
        x = rearrange(token, 'B T X Y C -> B C T X Y')

        for layer in self.decoder_layers:
            x = layer(x)

        video = self.conv_out(x)
        return rearrange(video, 'B C T X Y -> B T X Y C')[:, -derised_nb_frame:, :self.cfg.image_size[0], :self.cfg.image_size[1], :]


@torch.compile
class RegularEncoderDecoder2D(AutoEncoder):
    """
    2D Regular Grid Variational Autoencoder for PDE Solutions.

    This encoder handles PDE solutions defined on regular (uniform) 2D grids.
    It uses a convolutional architecture adapted from video generation models
    to efficiently compress spatio-temporal 2D PDE data.

    Suitable for problems with uniform 2D spatial discretization, such as
    spectral methods or finite difference schemes on regular rectangular grids.

    Args:
        cfg: Configuration object with encoder hyperparameters
    """
    def __init__(self, cfg):
        super().__init__(cfg)
        self.cfg = cfg

        # Build compressor module
        self.compressor = _RegularCompressor2D(cfg.model)
        self.token_dim = cfg.model.token_dim
        self.w, self.h = cfg.model.image_size

    def encode(self, u, coords):
        B, T, X, C = u.shape
        u = rearrange(u, 'B T (X Y) C -> B T X Y C', X=self.w, Y=self.h)
        token = self.compressor.encode(u)
        return token

    def decode(self, token, new_coords):
        B, T, X, C = new_coords.shape
        derised_nb_frame = T
        u = self.compressor.decode(token, derised_nb_frame=derised_nb_frame)
        return u

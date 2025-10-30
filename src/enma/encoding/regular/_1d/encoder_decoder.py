import torch
import torch.nn as nn
from torch import Tensor
from einops import rearrange

from enma.encoding.abstract import AutoEncoder
from enma.encoding.irregular._1d.convlayer import (
    CausalConv2d, SpatialDownsample2x1d, SpatialUpsample2x1d,
    TimeDownsample2x, TimeUpsample2x, ResidualUnit, ResidualUnitDiffChan
)
from enma.encoding.irregular.utils import cast_list, safe_get_index, default, pad_at_dim


class _RegularCompressor1D(AutoEncoder):
    """Internal compressor implementation for 1D regular grids."""

    def __init__(self, cfg):
        super().__init__(cfg)
        self.cfg = cfg

        # Derived attributes
        ncompress_x = cfg.layers.count("compress_space")
        self.num_token = int(cfg.image_size // 2**ncompress_x)
        self.token_dim = cfg.token_dim

        # Initial and final convolutions
        self.conv_in = CausalConv2d(
            cfg.channels,
            cfg.init_dim,
            list(cfg.input_conv_kernel_size),
            pad_mode=cfg.pad_mode,
        )
        self.conv_out = CausalConv2d(
            cfg.init_dim,
            cfg.channels,
            list(cfg.output_conv_kernel_size),
            pad_mode=cfg.pad_mode,
        )

        # Encoder and decoder layers
        self.encoder_layers = nn.ModuleList()
        self.decoder_layers = nn.ModuleList()

        dim = dim_out = cfg.init_dim
        time_downsample_factor = 1

        for layer_def in cfg.layers:
            layer_type, *params = cast_list(layer_def)

            if layer_type == "residual":
                encoder_layer = ResidualUnit(dim, dim, cfg.residual_conv_kernel_size, num_groups=cfg.num_groups, pad_mode=cfg.pad_mode)
                decoder_layer = ResidualUnit(dim, dim, cfg.residual_conv_kernel_size, num_groups=cfg.num_groups, pad_mode=cfg.pad_mode)

            elif layer_type == "residual_c":
                dim_out = min(default(safe_get_index(params, 0), dim * 2), cfg.max_dim)
                encoder_layer = ResidualUnitDiffChan(dim, dim_out, cfg.residual_conv_kernel_size, num_groups=cfg.num_groups, pad_mode=cfg.pad_mode)
                decoder_layer = ResidualUnitDiffChan(dim_out, dim, cfg.residual_conv_kernel_size, num_groups=cfg.num_groups, pad_mode=cfg.pad_mode)

            elif layer_type == "compress_space_c":
                encoder_layer = SpatialDownsample2x1d(dim, dim)
                decoder_layer = SpatialUpsample2x1d(dim, dim)

            elif layer_type == "compress_time_c":
                encoder_layer = TimeDownsample2x(dim, dim)
                decoder_layer = TimeUpsample2x(dim, dim)
                time_downsample_factor *= 2

            elif layer_type == "compress_time_channel":
                dim_out = min(default(safe_get_index(params, 0), dim * 2), cfg.max_dim)
                encoder_layer = TimeDownsample2x(dim, dim_out)
                decoder_layer = TimeUpsample2x(dim_out, dim)
                time_downsample_factor *= 2

            elif layer_type == "compress_space":
                dim_out = min(default(safe_get_index(params, 0), dim * 2), cfg.max_dim)
                encoder_layer = SpatialDownsample2x1d(dim, dim_out)
                decoder_layer = SpatialUpsample2x1d(dim_out, dim)

            elif layer_type == "compress_time":
                dim_out = min(default(safe_get_index(params, 0), dim * 2), cfg.max_dim)
                encoder_layer = TimeDownsample2x(dim, dim_out)
                decoder_layer = TimeUpsample2x(dim_out, dim)
                time_downsample_factor *= 2
            else:
                raise ValueError(f"Unknown layer type '{layer_type}'")

            self.encoder_layers.append(encoder_layer)
            self.decoder_layers.insert(0, decoder_layer)
            dim = dim_out

        # Final bottleneck transformation
        self.encoder_layers.append(ResidualUnitDiffChan(dim, self.token_dim, cfg.residual_conv_kernel_size, num_groups=cfg.num_groups, pad_mode=cfg.pad_mode))
        self.decoder_layers.insert(0, ResidualUnitDiffChan(self.token_dim, dim, cfg.residual_conv_kernel_size, num_groups=0, pad_mode=cfg.pad_mode))

        # Save spatial/temporal metadata
        self.time_downsample_factor = time_downsample_factor
        self.time_padding = time_downsample_factor - 1

    @property
    def device(self):
        return self.conv_in.weight.device

    def encode(self, video: Tensor, video_contains_first_frame=True):
        video = rearrange(video, "B T X C -> B C T X")

        video = self.conv_in(video)

        for layer in self.encoder_layers:
            video = layer(video)

        return rearrange(video, "B C T X -> B T X C")

    def decode(self, token: Tensor, video_contains_first_frame=True, derised_nb_frame=1):
        x = rearrange(token, "B T X C -> B C T X")

        for layer in self.decoder_layers:
            x = layer(x)

        video = self.conv_out(x)
        return rearrange(video, "B C T X -> B T X C")[:, -derised_nb_frame:, :self.cfg.image_size, :]


@torch.compile
class RegularEncoderDecoder1D(AutoEncoder):
    """
    1D Regular Grid Variational Autoencoder for PDE Solutions.

    This encoder handles PDE solutions defined on regular (uniform) 1D grids.
    It uses a convolutional architecture adapted from video generation models
    to efficiently compress spatio-temporal PDE data.

    Suitable for problems with uniform spatial discretization, such as
    spectral methods or finite difference schemes on regular grids.

    Args:
        cfg: Configuration object with encoder hyperparameters
    """
    def __init__(self, cfg):
        super().__init__(cfg)
        self.cfg = cfg

        # Build compressor module
        self.compressor = _RegularCompressor1D(cfg.model)
        self.token_dim = cfg.model.token_dim

        # One-time debug flags
        self._shown = {"input": True, "grid": True, "token": True, "decoded": True, "output": True}

    def encode(self, u, coords):
        B, T, X, C = u.shape
        token = self.compressor.encode(u)
        return token

    def decode(self, token, new_coords):
        B, T, X, C = new_coords.shape
        derised_nb_frame = T
        u = self.compressor.decode(token, derised_nb_frame=derised_nb_frame)
        return u

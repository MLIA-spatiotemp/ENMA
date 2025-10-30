import torch
import torch.nn as nn
from torch import Tensor, einsum
import torch.nn.functional as F
from functools import wraps, partial
from einops import rearrange, repeat, reduce, pack, unpack
from einops.layers.torch import Rearrange
import einops

from enma.encoding.abstract import AutoEncoder
from enma.encoding.irregular._2d.convlayer import CausalConv3d, SpatialDownsample2x2d, SpatialUpsample2x2d, TimeDownsample2x, TimeUpsample2x, ResidualUnit, ResidualUnitDiffChan
from enma.encoding.irregular.utils import cast_list, safe_get_index, default, Sequential, pad_at_dim

class RegularEncoderDecoder2D(AutoEncoder):
    def __init__(self, cfg):
        super().__init__(cfg)
        self.cfg = cfg

        ncompress_x = cfg.layers.count("compress_space")
        ncompress_t = cfg.layers.count("compress_time")

        self.num_token = (
            cfg.inner_image_size[0] // 2**ncompress_x,
            cfg.inner_image_size[1] // 2**ncompress_x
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

        # self.fmap_size = layer_fmap_size
        self.time_downsample_factor = time_downsample_factor
        self.time_padding = time_downsample_factor - 1

    @property
    def device(self):
        return self.conv_in.weight.device

    def encode(self, video: Tensor, video_contains_first_frame=True):
        video = rearrange(video, 'B T X Y C -> B C T X Y')

        video = self.conv_in(video)

        for layer in self.encoder_layers:
            video = layer(video)

        return rearrange(video, 'B C T X Y -> B T X Y C')

    def decode(self, token: Tensor, video_contains_first_frame=True, derised_nb_frame=1):
        x = rearrange(token, 'B T X Y C -> B C T X Y')

        for layer in self.decoder_layers:
            x = layer(x)

        video = self.conv_out(x)
        return rearrange(video, 'B C T X Y -> B T X Y C')[:, -derised_nb_frame:, :self.cfg.inner_image_size[0], :self.cfg.inner_image_size[1], :]
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops.layers.torch import Rearrange
from einops import rearrange, repeat, reduce, pack, unpack
from torch import einsum

from enma.encoding.irregular.utils import cast_list, is_odd, Sequential, default, identity, pack_one, unpack_one


class GroupNormSpatial(nn.Module):
    """GroupNorm applied independently per time-step."""

    def __init__(self, num_groups: int, num_channels: int, epsilon: float = 1e-5, affine: bool = True):
        super().__init__()
        self.norm_fn = nn.GroupNorm(num_groups=num_groups, num_channels=num_channels, eps=epsilon, affine=affine)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        if inputs.ndim == 4:  # video-like: (batch, channels, frames, positions)
            b, c, t, h = inputs.shape
            inputs = rearrange(inputs, "b c t h -> (b t) c h")
            out = self.norm_fn(inputs)
            return rearrange(out, "(b t) c h -> b c t h", b=b, t=t)
        return self.norm_fn(inputs)

class SqueezeExcit1d(nn.Module):
    # global context network - attention-esque squeeze-excite variant (https://arxiv.org/abs/2012.13375)

    def __init__(
        self,
        dim,
        dim_out = None,
        *,
        dim_hidden_min = 16,
        init_bias = -10,
        use_conv_shortcut = False
    ):
        super().__init__()
        dim_out = default(dim_out, dim)
        self.use_conv_shortcut = use_conv_shortcut

        self.to_k = nn.Conv1d(dim, 1, 1)
        dim_hidden = max(dim_hidden_min, dim_out // 2)

        self.net = nn.Sequential(
            nn.Conv1d(dim, dim_hidden, 1),
            nn.LeakyReLU(0.1),
            nn.Conv1d(dim_hidden, dim_out, 1),
            nn.Sigmoid()
        )

        nn.init.zeros_(self.net[-2].weight)
        nn.init.constant_(self.net[-2].bias, init_bias)

        self.dim = dim
        self.dim_out = dim_out
        if dim != dim_out:
            self.shortcut = nn.Conv1d(
                dim,
                dim_out,
                kernel_size=1,
                padding=0,
                padding_mode="zeros",
                bias=False,
            )

    def forward(self, x):
        orig_input, batch = x, x.shape[0]
        is_video = x.ndim == 4

        if is_video:
            x = rearrange(x, 'b c f h -> (b f) c h')

        context = self.to_k(x)
        video = x

        context = rearrange(context, 'b c h -> b c (h)').softmax(dim = -1)
        spatial_flattened_input = rearrange(x, 'b c h -> b c (h)')

        out = einsum('b i n, b c n -> b c i', context, spatial_flattened_input)
        gates = self.net(out)

        if is_video:
            gates = rearrange(gates, '(b f) c h -> b c f h', b = batch)
        
        if self.dim != self.dim_out:
            orig_input = self.shortcut(x)
            orig_input = rearrange(orig_input, '(b f) c h -> b c f h', b = batch)
        out = gates * orig_input
        return out

class Residual(nn.Module):
    def __init__(self, fn: nn.Module):
        super().__init__()
        self.fn = fn

    def forward(self, x, **kwargs):
        return self.fn(x, **kwargs) + x

def ResidualUnit(
    dim,
    dim_out, 
    kernel_size: int | tuple[int, int],
    pad_mode: str = 'constant',
    num_groups: int = 8,
    ):
    net = Sequential(
        GroupNormSpatial(num_groups, dim),
        CausalConv2d(dim, dim, kernel_size, pad_mode = pad_mode),
        nn.SiLU(),
        GroupNormSpatial(num_groups, dim),
        nn.Conv2d(dim, dim, 1),
        nn.SiLU(),
        SqueezeExcit1d(dim, dim_out)
    )
    return Residual(net)

class ResidualUnitDiffChan(nn.Module):
    def __init__(self, dim_in, dim_out, kernel_size, num_groups = 8, pad_mode = 'constant'):
        super().__init__()
        
        self.dim_in = dim_in
        self.dim_out = dim_out

        self.net = Sequential(
            GroupNormSpatial(num_groups, dim_in) if num_groups else nn.Identity(),
            CausalConv2d(dim_in, dim_in, kernel_size, pad_mode = pad_mode),
            nn.SiLU(),
            GroupNormSpatial(num_groups, dim_in) if num_groups else nn.Identity(),
            nn.Conv2d(dim_in, dim_in, 1),
            nn.SiLU(),
            SqueezeExcit1d(dim_in, dim_out)
        )

        if self.dim_in != self.dim_out:
            self.shortcut = nn.Conv1d(
                self.dim_in,
                self.dim_out,
                kernel_size=1,
                padding=0,
                padding_mode="zeros",
                bias=False,
            )
    
    def forward(self, x, **kwargs):
        batch = x.shape[0]
        is_video = x.ndim == 4
        new_x = x
        if self.dim_in != self.dim_out:
            if is_video:
                new_x = rearrange(x, 'b c f h -> (b f) c h')
            new_x = self.shortcut(new_x)
            new_x = rearrange(new_x, '(b f) c h -> b c f h', b = batch)
        return self.net(x, **kwargs) + new_x

class TimeUpsample2x(nn.Module):
    def __init__(
        self,
        dim,
        dim_out = None
    ):
        super().__init__()
        dim_out = default(dim_out, dim)
        conv = nn.Conv1d(dim, dim_out * 2, 1)

        self.net = nn.Sequential(
            conv,
            nn.SiLU(),
            Rearrange('b (c p) t -> b c (t p)', p = 2)
        )

        self.init_conv_(conv)

    def init_conv_(self, conv):
        o, i, t = conv.weight.shape
        conv_weight = torch.empty(o // 2, i, t)
        nn.init.kaiming_uniform_(conv_weight)
        conv_weight = repeat(conv_weight, 'o ... -> (o 2) ...')

        conv.weight.data.copy_(conv_weight)
        nn.init.zeros_(conv.bias.data)

    def forward(self, x):
        x = rearrange(x, 'b c t h -> b h c t')
        x, ps = pack_one(x, '* c t')

        out = self.net(x)

        out = unpack_one(out, ps, '* c t')
        out = rearrange(out, 'b h c t -> b c t h')
        return out
        
class TimeDownsample2x(nn.Module):
    def __init__(
        self,
        dim,
        dim_out = None,
        kernel_size = 3,
        antialias = False
    ):
        super().__init__()
        dim_out = default(dim_out, dim)
        self.maybe_blur = Blur() if antialias else identity
        self.time_causal_padding = (kernel_size - 1, 0)
        self.conv = nn.Conv1d(dim, dim_out, kernel_size, stride = 2)

    def forward(self, x):
        x = self.maybe_blur(x, time_only = True)

        x = rearrange(x, 'b c t h -> b h c t')
        x, ps = pack_one(x, '* c t')
        x = F.pad(x, self.time_causal_padding)
        out = self.conv(x)

        out = unpack_one(out, ps, '* c t')
        out = rearrange(out, 'b h c t -> b c t h')
        return out

# depth to space upsamples
class SpatialUpsample2x1d(nn.Module):
    def __init__(
        self,
        dim,
        dim_out = None
    ):
        super().__init__()
        dim_out = default(dim_out, dim)
        conv = nn.Conv1d(dim, dim_out * 2, 1)

        self.net = nn.Sequential(
            conv,
            nn.SiLU(),
            Rearrange('b (c p1) h -> b c (h p1)', p1 = 2)
        )

        self.init_conv_(conv)

    def init_conv_(self, conv):
        o, i, h = conv.weight.shape
        conv_weight = torch.empty(o // 2, i, h)
        nn.init.kaiming_uniform_(conv_weight)
        conv_weight = repeat(conv_weight, 'o ... -> (o 2) ...')

        conv.weight.data.copy_(conv_weight)
        nn.init.zeros_(conv.bias.data)

    def forward(self, x):
        x = rearrange(x, 'b c t h -> b t c h')
        x, ps = pack_one(x, '* c h')

        out = self.net(x)

        out = unpack_one(out, ps, '* c h')
        out = rearrange(out, 'b t c h -> b c t h')
        return out

class SpatialDownsample2x1d(nn.Module):
    def __init__(
        self,
        dim,
        dim_out = None,
        kernel_size = 3,
        antialias = False
    ):
        super().__init__()
        dim_out = default(dim_out, dim)
        self.maybe_blur = Blur() if antialias else identity
        self.conv = nn.Conv1d(dim, dim_out, kernel_size, stride = 2, padding = kernel_size // 2)

    def forward(self, x):
        x = self.maybe_blur(x, space_only = True)

        x = rearrange(x, 'b c t h -> b t c h')
        x, ps = pack_one(x, '* c h')

        out = self.conv(x)

        out = unpack_one(out, ps, '* c h')
        out = rearrange(out, 'b t c h -> b c t h')
        return out

class CausalConv2d(nn.Module):
    def __init__(
        self,
        chan_in,
        chan_out,
        kernel_size: int | tuple[int, int],
        pad_mode = 'constant',
        **kwargs
    ):
        super().__init__()
        kernel_size = cast_list(kernel_size, 2)

        time_kernel_size, height_kernel_size = kernel_size

        assert is_odd(height_kernel_size)

        dilation = kwargs.pop('dilation', 1)
        stride = kwargs.pop('stride', 1)

        self.pad_mode_space = pad_mode
        self.time_pad = dilation * (time_kernel_size - 1) + (1 - stride)
        self.height_pad = height_kernel_size // 2

        stride = (stride, 1)
        dilation = (dilation, 1)
        self.conv = nn.Conv2d(chan_in, chan_out, kernel_size, stride = stride, dilation = dilation, **kwargs)

    def forward(self, x):
        if self.time_pad > 0:
            x = F.pad(x, (0, 0, self.time_pad, 0), mode='constant')

        if self.height_pad > 0:
            x = F.pad(
                x,
                (self.height_pad, self.height_pad, 0, 0),
                mode=self.pad_mode_space
            )

        return self.conv(x)

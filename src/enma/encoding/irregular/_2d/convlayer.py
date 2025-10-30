import torch
import torch.nn as nn
import torch.nn.functional as F
from einops.layers.torch import Rearrange
from einops import rearrange, repeat, reduce, pack, unpack
from torch import einsum

from enma.encoding.irregular.utils import cast_list, is_odd, Sequential, default, identity, pack_one, unpack_one, cast_tuple


class GroupNormSpatial(nn.Module):
    """GroupNorm with spatial dimensions ignored."""
    def __init__(self, num_groups, num_channels, epsilon: float = 1e-5, affine=True):
        super().__init__()
        self.norm_fn = nn.GroupNorm(num_groups=num_groups, num_channels=num_channels, eps=epsilon, affine=affine)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        if inputs.ndim == 5: # video
            b, c, t, h, w = inputs.shape
            inputs = rearrange(inputs, "b c t h w -> (b t) c h w")
            out = self.norm_fn(inputs)
            return rearrange(out, "(b t) c h w -> b c t h w", b=b, t=t)
        else: # Image, b c h w -> b c h w
            out = self.norm_fn(inputs)
            return out
            
class SqueezeExcite2d(nn.Module):
    def __init__(
        self,
        dim,
        dim_out=None,
        *,
        dim_hidden_min=16,
        init_bias=-10,
        use_conv_shortcut=False,
    ):
        super().__init__()
        dim_out = dim_out or dim
        self.use_conv_shortcut = use_conv_shortcut

        self.to_k = nn.Conv2d(dim, 1, kernel_size=1)
        dim_hidden = max(dim_hidden_min, dim_out // 2)

        self.net = nn.Sequential(
            nn.Conv2d(dim, dim_hidden, 1),
            nn.LeakyReLU(0.1),
            nn.Conv2d(dim_hidden, dim_out, 1),
            nn.Sigmoid()
        )

        nn.init.zeros_(self.net[2].weight)
        nn.init.constant_(self.net[2].bias, init_bias)

        self.dim = dim
        self.dim_out = dim_out

        if dim != dim_out:
            self.shortcut = nn.Conv2d(dim, dim_out, kernel_size=1, bias=False)

    def forward(self, x):
        batch = x.shape[0]
        is_video = (x.ndim == 5)

        if is_video:
            x = rearrange(x, 'b c f h w -> (b f) c h w')

        context = self.to_k(x)                  # (B, 1, H, W)
        context = context.view(context.shape[0], 1, -1)  # (B, 1, HW)
        context = context.softmax(dim=-1)

        spatial_flat = x.view(x.shape[0], x.shape[1], -1) # (B, C, HW)

        out = torch.einsum('b i n, b c n -> b c i', context, spatial_flat)  # (B, C, 1)
        out = out.view(out.shape[0], out.shape[1], 1, 1)  # (B, C, 1, 1)

        gates = self.net(out)

        if self.dim != self.dim_out:
            shortcut = self.shortcut(x)
        else:
            shortcut = x

        out = gates * shortcut

        if is_video:
            out = rearrange(out, '(b f) c h w -> b c f h w', b=batch)
        return out

class Residual(nn.Module):
    def __init__(self, fn: nn.Module):
        super().__init__()
        self.fn = fn

    def forward(self, x, **kwargs):
        batch = x.shape[0]
        video = x

        return self.fn(x, **kwargs) + x

def ResidualUnit(
    dim,
    kernel_size,
    pad_mode: str = 'constant',
    num_groups: int = 8,
):
    net = Sequential(
        GroupNormSpatial(num_groups, dim),
        CausalConv3d(dim, dim, kernel_size, pad_mode = pad_mode),
        nn.SiLU(),
        GroupNormSpatial(num_groups, dim),
        nn.Conv3d(dim, dim, 1),
        nn.SiLU(),
        SqueezeExcite2d(dim)
    )
    return Residual(net)

class ResidualUnitDiffChan(nn.Module):
    def __init__(self, dim_in, dim_out, kernel_size, num_groups = 8, pad_mode = 'constant'):
        super().__init__()
        
        self.dim_in = dim_in
        self.dim_out = dim_out

        self.net = Sequential(
            GroupNormSpatial(num_groups, dim_in) if num_groups else nn.Identity(),
            CausalConv3d(dim_in, dim_in, kernel_size, pad_mode = pad_mode),
            nn.SiLU(),
            GroupNormSpatial(num_groups, dim_in) if num_groups else nn.Identity(),
            nn.Conv3d(dim_in, dim_in, 1),
            nn.SiLU(),
            SqueezeExcite2d(dim_in, dim_out)
        )

        if self.dim_in != self.dim_out:
            self.shortcut = nn.Conv2d(
                self.dim_in,
                self.dim_out,
                kernel_size=1,
                padding=0,
                padding_mode="zeros",
                bias=False,
            )
    
    def forward(self, x, **kwargs):
        batch = x.shape[0]
        is_video = x.ndim == 5
        new_x = x

        if self.dim_in != self.dim_out:
            if is_video:
                new_x = rearrange(x, 'b c f h w -> (b f) c h w')
            new_x = self.shortcut(new_x)
            new_x = rearrange(new_x, '(b f) c h w -> b c f h w', b = batch)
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
        x = rearrange(x, 'b c t h w -> b h w c t')
        x, ps = pack_one(x, '* c t')

        out = self.net(x)

        out = unpack_one(out, ps, '* c t')
        out = rearrange(out, 'b h w c t -> b c t h w')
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
        self.conv = nn.Conv1d(dim, dim_out, kernel_size, stride = 2) # TODO check

    def forward(self, x):
        x = self.maybe_blur(x, time_only = True)

        x = rearrange(x, 'b c t h w -> b h w c t')
        x, ps = pack_one(x, '* c t')
        x = F.pad(x, self.time_causal_padding)
        out = self.conv(x)

        out = unpack_one(out, ps, '* c t')
        out = rearrange(out, 'b h w c t -> b c t h w')
        return out

class SpatialDownsample2x2d(nn.Module):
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
        self.conv = nn.Conv2d(dim, dim_out, kernel_size, stride = 2, padding = kernel_size // 2)

    def forward(self, x):
        x = self.maybe_blur(x, space_only = True)

        x = rearrange(x, 'b c t h w -> b t c h w')
        x, ps = pack_one(x, '* c h w')

        out = self.conv(x)

        out = unpack_one(out, ps, '* c h w')
        out = rearrange(out, 'b t c h w -> b c t h w')
        return out

# depth to space upsamples
class SpatialUpsample2x2d(nn.Module):
    def __init__(
        self,
        dim,
        dim_out = None
    ):
        super().__init__()
        dim_out = default(dim_out, dim)
        conv = nn.Conv2d(dim, dim_out * 4, 1)

        self.net = nn.Sequential(
            conv,
            nn.SiLU(),
            Rearrange('b (c p1 p2) h w -> b c (h p1) (w p2)', p1 = 2, p2 = 2)
        )

        self.init_conv_(conv)


    def init_conv_(self, conv):
        o, i, h, w = conv.weight.shape
        conv_weight = torch.empty(o // 4, i, h, w)
        nn.init.kaiming_uniform_(conv_weight)
        conv_weight = repeat(conv_weight, 'o ... -> (o 4) ...')
        conv.weight.data.copy_(conv_weight)
        nn.init.zeros_(conv.bias.data)

    def forward(self, x):
        x = rearrange(x, 'b c t h w -> b t c h w')
        x, ps = pack_one(x, '* c h w')

        out = self.net(x)

        out = unpack_one(out, ps, '* c h w')
        out = rearrange(out, 'b t c h w -> b c t h w')
        return out
        
class CausalConv3d(nn.Module):
    def __init__(
        self,
        chan_in,
        chan_out,
        kernel_size,
        pad_mode = 'constant',
        **kwargs
    ):
        super().__init__()
        kernel_size = cast_tuple(kernel_size, 3)
        time_kernel_size, height_kernel_size, width_kernel_size = kernel_size

        assert is_odd(height_kernel_size) and is_odd(width_kernel_size)

        dilation = kwargs.pop('dilation', 1)
        stride = kwargs.pop('stride', 1)

        self.pad_mode_space = pad_mode         # 'circular' OK for H/W only
        self.time_pad = dilation * (time_kernel_size - 1) + (1 - stride)
        self.height_pad = height_kernel_size // 2
        self.width_pad = width_kernel_size // 2

        self.time_causal_padding = (self.width_pad, self.width_pad, self.height_pad, self.height_pad, self.time_pad, 0) # bc reversed cf torch doc

        stride = (stride, 1, 1)
        dilation = (dilation, 1, 1)
        self.conv = nn.Conv3d(chan_in, chan_out, kernel_size, stride = stride, dilation = dilation, **kwargs)

    def forward(self, x):
        # time: ALWAYS causal zeros
        if self.time_pad > 0:
            # (Wl,Wr,Hl,Hr,Tl,Tr) — T is the 3rd-from-last dim
            x = F.pad(x, (0,0, 0,0, self.time_pad, 0), mode='constant')

        # space: periodic/other per-config; no time pad here
        if self.height_pad > 0 or self.width_pad > 0:
            x = F.pad(
                x,
                (self.width_pad, self.width_pad, self.height_pad, self.height_pad, 0, 0),
                mode=self.pad_mode_space
            )
        return self.conv(x)

class CausalConvTranspose3d(nn.Module):
    def __init__(
        self,
        chan_in,
        chan_out,
        kernel_size,
        *,
        time_stride,
        **kwargs
    ):
        super().__init__()
        kernel_size = cast_tuple(kernel_size, 3)

        time_kernel_size, height_kernel_size, width_kernel_size = kernel_size

        assert is_odd(height_kernel_size) and is_odd(width_kernel_size)

        self.upsample_factor = time_stride

        height_pad = height_kernel_size // 2
        width_pad = width_kernel_size // 2

        stride = (time_stride, 1, 1)
        padding = (0, height_pad, width_pad)

        self.conv = nn.ConvTranspose3d(chan_in, chan_out, kernel_size, stride, padding = padding, **kwargs)

    def forward(self, x):
        assert x.ndim == 5
        t = x.shape[2]

        out = self.conv(x)

        out = out[..., :(t * self.upsample_factor), :, :]
        return out
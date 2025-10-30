"""Utility functions for ENMA process module."""

import math
import torch
import torch.nn as nn
from typing import Tuple
from collections.abc import Sequence
from einops import rearrange

def mean_flat(tensor):
    """
    Take the mean over all non-batch dimensions.
    """
    return tensor.mean(dim=list(range(1, len(tensor.shape))))

def get_num_pred(seq_len, L, device='cuda', schedule_type='cosine', **kwargs):
    """
    Generate a schedule for the number of tokens to predict at each step.

    Args:
        seq_len: Total sequence length
        L: Number of prediction steps
        device: Device to put the tensor on
        schedule_type: Type of schedule ('cosine', 'linear', 'exponential', 'reverse_exponential')
        **kwargs: Additional arguments for schedule (e.g., alpha for exponential)

    Returns:
        Tensor of shape (L,) with number of tokens to predict at each step
    """
    if L > seq_len:
        raise ValueError("L must be <= seq_len")

    # Compute cumulative schedule based on type
    def cosine_schedule():
        return [(1 - math.cos(math.pi * i / L)) / 2 * seq_len for i in range(L + 1)]

    def linear_schedule():
        return [i / L * seq_len for i in range(L + 1)]

    def exponential_schedule(alpha=1.5):
        weights = [alpha ** i for i in range(L)]
        total = sum(weights)
        cum = [0]
        acc = 0
        for w in weights:
            acc += w / total * seq_len
            cum.append(acc)
        return cum

    def reverse_exponential_schedule(alpha=1.5):
        weights = [alpha ** i for i in reversed(range(L))]
        total = sum(weights)
        cum = [0]
        acc = 0
        for w in weights:
            acc += w / total * seq_len
            cum.append(acc)
        return cum

    def polynomial_schedule(power=2.0):
        return [(i / L) ** power * seq_len for i in range(L + 1)]

    # Select schedule
    if schedule_type == 'cosine':
        cum = cosine_schedule()
    elif schedule_type == 'linear':
        cum = linear_schedule()
    elif schedule_type == 'exponential':
        cum = exponential_schedule(**kwargs)
    elif schedule_type == 'reverse_exponential':
        cum = reverse_exponential_schedule(**kwargs)
    else:
        raise ValueError(f"Unknown schedule type: {schedule_type}")

    # Convert to discrete steps
    sched = [max(1, round(cum[i+1] - cum[i])) for i in range(L)]
    sched[-1] += seq_len - sum(sched)

    # Ensure at least one token remains masked until the end
    tokens, out = 0, []
    for s in sched:
        rem = seq_len - tokens
        s = max(1, min(s, rem - 1 if rem > 1 else 1))
        out.append(s)
        tokens += s

    return torch.tensor(out, device=device)


def block_lower_triangular_mask(block_size, block_num, use_float=False):
    """
    Create a block lower triangular boolean mask.

    Upper right part will be 1s and represent locations to ignore.

    Args:
        block_size: Size of each block
        block_num: Number of blocks
        use_float: If True, return float mask with -inf for masked positions

    Returns:
        Boolean or float mask tensor
    """
    matrix_size = block_size * block_num
    lower_tri_mask = torch.tril(torch.ones(matrix_size, matrix_size, dtype=torch.bool))
    block = torch.ones(block_size, block_size, dtype=torch.bool)
    blocks = torch.block_diag(*[block for _ in range(block_num)])
    final_mask = torch.logical_or(lower_tri_mask, blocks)

    if use_float:
        return torch.zeros_like(final_mask, dtype=torch.float32).masked_fill_(~final_mask, float("-inf"))
    else:
        return ~final_mask


def block_causal(b, h, q_idx, kv_idx, block_size):
    """Check if a position is block-causal."""
    return (q_idx // block_size) >= (kv_idx // block_size)


def get_time_discretization(nfes: int, rho=7):
    """
    Generate time discretization for flow matching.

    Args:
        nfes: Number of function evaluations
        rho: Density parameter controlling time distribution

    Returns:
        Tensor of time points
    """
    step_indices = torch.arange(nfes, dtype=torch.float64)
    sigma_min = 0.002
    sigma_max = 80.0
    sigma_vec = (
        sigma_max ** (1 / rho)
        + step_indices / (nfes - 1) * (sigma_min ** (1 / rho) - sigma_max ** (1 / rho))
    ) ** rho
    sigma_vec = torch.cat([sigma_vec, torch.zeros_like(sigma_vec[:1])])
    time_vec = (sigma_vec / (1 + sigma_vec)).squeeze()
    t_samples = 1.0 - torch.clip(time_vec, min=0.0, max=1.0)
    return t_samples


class PatchEmbed1D(nn.Module):
    """
    1D Patch embedding for spatiotemporal data shaped (B, T, X, C).

    Applies Conv1D patch projection over the spatial dimension X per time step.
    Includes patchify/unpatchify utilities using einops.

    Args:
        in_channels: Number of input channels
        embed_dim: Embedding dimension
        patch_size: Size of each patch
    """

    def __init__(self, in_channels, embed_dim, patch_size):
        super().__init__()
        if isinstance(patch_size, Sequence) and not isinstance(patch_size, (str, bytes)):
            patch_size = int(list(patch_size)[0])
        self.patch_size = int(patch_size)
        self.proj = nn.Conv1d(in_channels, embed_dim, kernel_size=self.patch_size, stride=self.patch_size)
        self.in_channels = in_channels
        self.embed_dim = embed_dim

    def forward(self, x):
        if x.ndim == 4:
            # (B, T, X, C)
            B, T, X, C = x.shape
            assert C == self.in_channels, f"Expected C={self.in_channels}, got {C}"
            x = x.permute(0, 1, 3, 2)        # (B, T, C, X)
            x = x.flatten(0, 1)              # (B*T, C, X)
            x = self.proj(x)                 # (B*T, D, L)
            L = x.shape[-1]
            x = x.transpose(1, 2)            # (B*T, L, D)
            x = x.view(B, T, L, self.embed_dim)  # (B, T, L, D)
            return x

        elif x.ndim == 3:
            # (B, X, C)
            B, X, C = x.shape
            assert C == self.in_channels, f"Expected C={self.in_channels}, got {C}"
            x = x.permute(0, 2, 1)           # (B, C, X)
            x = self.proj(x)                 # (B, D, L)
            x = x.transpose(1, 2)            # (B, L, D)
            return x

    def patchify(self, x):
        """
        (B, T, X, C) -> (B, T, N, patch_size * C)
        """
        B, T, X, C = x.shape
        p = self.patch_size
        return rearrange(x, 'b t (n p) c -> b t n (p c)', p=p)

    def unpatchify(self, x, X):
        """
        (B, N, patch_size * C) -> (B, T, X, C)
        """
        B, N, D = x.shape
        p = self.patch_size
        C = D // p
        return rearrange(x, 'b n (p c) -> b (n p) c', p=p, c=C)


class PatchEmbed2D(nn.Module):
    """
    2D Patch embedding for spatiotemporal data shaped (B, T, X, Y, C).

    Applies Conv2D patch projection over (X, Y) per frame.
    Includes patchify/unpatchify utilities using einops.

    Args:
        in_channels: Number of input channels
        embed_dim: Embedding dimension
        patch_size: Size of each patch (applied to both dimensions)
    """

    def __init__(self, in_channels, embed_dim, patch_size):
        super().__init__()
        if isinstance(patch_size, Sequence) and not isinstance(patch_size, (str, bytes)):
            patch_vals = list(patch_size)
            if len(patch_vals) == 1:
                patch_vals = patch_vals * 2
        else:
            patch_vals = [patch_size, patch_size]
        patch_x, patch_y = int(patch_vals[0]), int(patch_vals[1])
        self.patch_size = (patch_x, patch_y)
        self.proj = nn.Conv2d(in_channels, embed_dim, kernel_size=self.patch_size, stride=self.patch_size)
        self.in_channels = in_channels
        self.embed_dim = embed_dim

    def forward(self, x):
        if x.ndim == 5:
            # Video case: (B, T, X, Y, C)
            B, T, X, Y, C = x.shape
            assert C == self.in_channels, f"Expected C={self.in_channels}, got {C}"
            x = x.permute(0, 1, 4, 2, 3)        # (B, T, C, X, Y)
            x = x.flatten(0, 1)                 # (B*T, C, X, Y)
            x = self.proj(x)                    # (B*T, D, H', W')
            H, W = x.shape[-2:]
            x = x.flatten(2).transpose(1, 2)    # (B*T, N, D)
            x = x.view(B, T, H * W, self.embed_dim)  # (B, T, N, D)
            return x

        elif x.ndim == 4:
            # Image case: (B, X, Y, C)
            B, X, Y, C = x.shape
            assert C == self.in_channels, f"Expected C={self.in_channels}, got {C}"
            x = x.permute(0, 3, 1, 2)           # (B, C, X, Y)
            x = self.proj(x)                    # (B, D, H', W')
            H, W = x.shape[-2:]
            x = x.flatten(2).transpose(1, 2)    # (B, N, D)
            return x                            # (B, N, D)

    def patchify(self, x):
        """
        (B, T, X, Y, C) -> (B, T, N, patch_size * C)
        """
        B, T, X, Y, C = x.shape
        px, py = self.patch_size
        return rearrange(x, 'b t (h ph) (w pw) c -> b t (h w) (ph pw c)', ph=px, pw=py)

    def unpatchify(self, x, num_tokens):
        """
        (B, N, patch_size * C) -> (B, X, Y, C) with explicit spatial dimensions.
        """
        if isinstance(num_tokens, Sequence) and not isinstance(num_tokens, (str, bytes)):
            tokens_vals = list(num_tokens)
            X = int(tokens_vals[0])
            Y = int(tokens_vals[1]) if len(tokens_vals) > 1 else int(tokens_vals[0])
        else:
            X = Y = int(num_tokens)
        B, N, patch_vec_dim = x.shape
        px, py = self.patch_size
        h, w = X // px, Y // py
        C = patch_vec_dim // (px * py)
        return rearrange(x, 'b (h w) (ph pw c) -> b (h ph) (w pw) c', h=h, w=w, ph=px, pw=py, c=C)


class PosEmbed(nn.Module):
    """
    Position embedding layer for 1D spatial dimension.

    Args:
        dim: Embedding dimension
        x_size: Base spatial size
    """

    def __init__(self, dim, x_size=16):
        super(PosEmbed, self).__init__()
        self.base_x, self.space_embed = x_size, None
        self.freq_x = 1 / (10000 ** (torch.arange(dim // 2, dtype=torch.float32) / (dim // 2)))

    def get_space_embed(self, device=None, dtype=None) -> torch.Tensor:
        x = self.base_x
        if self.space_embed is not None and self.space_embed.size(0) == x:
            return self.space_embed
        grid_x = torch.arange(x, dtype=torch.float32) * (self.base_x / x)
        freq_x = grid_x.view(-1, 1).mul(self.freq_x)
        embed = torch.cat([freq_x.sin(), freq_x.cos()], dim=-1).unsqueeze(0).unsqueeze(0)
        self.space_embed = embed.to(device=device, dtype=dtype)
        return self.space_embed

    def forward(self, x) -> torch.Tensor:
        space_embed = self.get_space_embed(x.device, x.dtype).squeeze(0)
        return x + space_embed


class PosEmbed2D(nn.Module):
    """
    Position embedding layer for 2D spatial dimension.

    Args:
        dim: Embedding dimension
        base_size: Base spatial size (height, width)
    """

    def __init__(self, dim, base_size=(16, 16)):
        super(PosEmbed2D, self).__init__()
        (self.base_h, self.base_w), self.space_embed = base_size, None
        self.freq_hw = 1 / (10000 ** (torch.arange(dim // 4, dtype=torch.float32) / (dim // 4)))

    def get_space_embed(self, device=None, dtype=None) -> torch.Tensor:
        h, w = self.base_h, self.base_w
        if self.space_embed is not None and self.space_embed.size(0) == h * w:
            return self.space_embed
        grid_h = torch.arange(h, dtype=torch.float32) * (self.base_h / h)
        grid_w = torch.arange(w, dtype=torch.float32) * (self.base_w / w)
        grid_w, grid_h = torch.meshgrid(grid_w, grid_h, indexing="xy")
        freq_w, freq_h = [_.reshape(-1, 1) * self.freq_hw.unsqueeze(0) for _ in (grid_w, grid_h)]
        embed = torch.cat([freq_w.sin(), freq_w.cos(), freq_h.sin(), freq_h.cos()], dim=-1).unsqueeze(0).unsqueeze(0)
        self.space_embed = embed.to(device=device, dtype=dtype)
        return self.space_embed

    def forward(self, x) -> torch.Tensor:
        space_embed = self.get_space_embed(x.device, x.dtype).squeeze(0)
        return x + space_embed

class AdaLayerNormZero(nn.Module):
    """Adaptive LayerNorm with residual stats."""

    def __init__(self, dim, rank=None, num_stats=2, eps=1e-6):
        super(AdaLayerNormZero, self).__init__()
        self.lora = nn.Linear(dim, rank, bias=False) if rank else nn.Identity()
        self.proj = nn.Linear(rank if rank else dim, num_stats * dim)
        self.norm = nn.LayerNorm(dim, eps, elementwise_affine=False) if eps else nn.Identity()
        self.activation, self.num_stats = nn.SiLU(), num_stats

    def forward(self, x, z) -> Tuple[torch.Tensor, Tuple[torch.Tensor, ...]]:
        stats = self.proj(self.lora(self.activation(z))).chunk(self.num_stats, dim=-1)
        return self.norm(x).mul(1 + stats[0]).add_(stats[1]), stats[2:]

class AdaLayerNorm(AdaLayerNormZero):
    """Adaptive LayerNorm."""

    def __init__(self, dim, rank=None, eps=1e-6):
        super(AdaLayerNorm, self).__init__(dim, rank, num_stats=2, eps=eps)

    def forward(self, x, z) -> torch.Tensor:
        return super().forward(x, z)[0]

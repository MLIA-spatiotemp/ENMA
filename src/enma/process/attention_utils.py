import copy
from typing import Callable, Optional, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch.nn.attention.flex_attention import flex_attention

from enma.process.kv_cache import KVCache

"""--------------- Attention Variants ---------------"""

def _get_clones(module, num_layers):
    return nn.ModuleList(copy.deepcopy(module) for _ in range(num_layers))

class MultiheadAttention(nn.Module):

    def __init__(self, embed_dim, num_heads, dropout=0.0, bias=True, qk_norm=False):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.dropout = dropout
        self.head_dim = embed_dim // num_heads
        assert self.head_dim * num_heads == self.embed_dim, "embed_dim must be divisible by num_heads"

        self.qkv = nn.Linear(embed_dim, 3 * embed_dim, bias)
        self.out_proj = nn.Linear(embed_dim, embed_dim, bias)

        self.q_norm = nn.LayerNorm(self.head_dim, eps=1e-6) if qk_norm else nn.Identity()
        self.k_norm = nn.LayerNorm(self.head_dim, eps=1e-6) if qk_norm else nn.Identity()

    def forward(
        self,
        x,
        key_padding_mask=None,
        attn_mask=None,
        block_mask=None,
        is_causal=False,
        cache=None,
    ):
        B, N, C = x.shape

        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)

        q = self.q_norm(q).to(q.dtype)
        k = self.k_norm(k).to(q.dtype)

        k_len = k.size(2)
        if cache is not None:
            k, v = cache.update(k, v)
            k_len = k.size(2)

        # process and merge masks
        key_padding_mask = F._canonical_mask(
            mask=key_padding_mask,
            mask_name="key_padding_mask",
            other_type=F._none_or_dtype(attn_mask),
            other_name="attn_mask",
            target_type=x.dtype,
        )
        attn_mask = F._canonical_mask(
            mask=attn_mask,
            mask_name="attn_mask",
            other_type=None,
            other_name="",
            target_type=x.dtype,
            check_other=False,
        )
        if key_padding_mask is not None:
            expected_shape = (B, k_len)
            if key_padding_mask.shape != expected_shape:
                raise ValueError(
                    f"expecting key_padding_mask shape of {expected_shape}, but got {key_padding_mask.shape}"
                )
            key_padding_mask = key_padding_mask.view(B, 1, 1, k_len).expand(-1, self.num_heads, -1, -1)
            if attn_mask is None:
                attn_mask = key_padding_mask
            else:
                attn_mask = attn_mask + key_padding_mask

        dropout_p = 0.0 if not self.training else self.dropout

        # with sdpa_kernel(SDPBackend.CUDNN_ATTENTION):
        output = F.scaled_dot_product_attention(
            q, k, v, attn_mask, dropout_p, is_causal
        )  # (bs, n_heads, seq_len, head_dim)

        output = output.transpose(1, 2).contiguous().view(B, N, -1)
        return self.out_proj(output)

class MultiheadFlexAttention(MultiheadAttention):

    def __init__(self, embed_dim, num_heads, dropout=0.0, bias=True, qk_norm=False):
        super().__init__(embed_dim, num_heads, dropout, bias, qk_norm)
        self.flex_sdpa = torch.compile(flex_attention, dynamic=False)

    def forward(
        self,
        x,
        key_padding_mask=None,
        attn_mask=None,
        block_mask=None,
        is_causal=False,
        cache=None,
    ):
        if not self.training:
            return super().forward(
                x,
                key_padding_mask=key_padding_mask,
                attn_mask=attn_mask,
                is_causal=is_causal,
                cache=cache,
            )

        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)

        q = self.q_norm(q).to(q.dtype)
        k = self.k_norm(k).to(q.dtype)

        if cache is not None:
            k, v = cache.update(k, v)

        output = self.spda(q, k, v, block_mask)

        output = output.transpose(1, 2).contiguous().view(B, N, -1)
        return self.out_proj(output)

    @torch.compiler.disable()  # torch.compile + flex attention is buggy
    def spda(self, q, k, v, block_mask):
        return self.flex_sdpa(q, k, v, block_mask=block_mask)  # (bs, n_heads, seq_len, head_dim)

class CustomTransformerEncoderLayer(nn.TransformerEncoderLayer):
    """
    Custom implementation of pytorch's TransformerEncoderLayer
    Source: https://pytorch.org/docs/stable/_modules/torch/nn/modules/transformer.html#TransformerEncoderLayer
    """

    def __init__(
        self,
        d_model: int,
        nhead: int,
        dim_feedforward: int = 2048,
        dropout: float = 0.1,
        activation: Union[str, Callable[[Tensor], Tensor]] = F.relu,
        layer_norm_eps: float = 1e-5,
        norm_first: bool = False,
        bias: bool = True,
        device=None,
        dtype=None,
        rotary=False,
        norm=nn.LayerNorm,
        qk_norm=False,
        flex_attn=False,
    ) -> None:
        factory_kwargs = {"device": device, "dtype": dtype}
        super(nn.TransformerEncoderLayer, self).__init__()

        if flex_attn:
            self.self_attn = MultiheadFlexAttention(d_model, nhead, dropout=dropout, bias=bias, qk_norm=qk_norm)
        else:
            self.self_attn = MultiheadAttention(d_model, nhead, dropout=dropout, bias=bias, qk_norm=qk_norm)
        # Implementation of Feedforward model
        if isinstance(activation, str) and activation.endswith("glu"):
            self.linear1 = nn.Linear(d_model, dim_feedforward * 2, bias=bias, **factory_kwargs)
        else:
            self.linear1 = nn.Linear(d_model, dim_feedforward, bias=bias, **factory_kwargs)
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.linear2 = nn.Linear(dim_feedforward, d_model, bias=bias, **factory_kwargs)
        if isinstance(activation, str):
            activation = get_activation(activation)()
        self.activation = activation

        self.norm_first = norm_first

        self.norm1 = norm(d_model, eps=layer_norm_eps, **factory_kwargs)
        self.norm2 = norm(d_model, eps=layer_norm_eps, **factory_kwargs)

        self.dropout1 = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.dropout2 = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(
        self,
        src: Tensor,
        src_mask: Optional[Tensor] = None,
        src_key_padding_mask: Optional[Tensor] = None,
        block_mask=None,
        is_causal: bool = False,
    ) -> Tensor:
        src_key_padding_mask = F._canonical_mask(
            mask=src_key_padding_mask,
            mask_name="src_key_padding_mask",
            other_type=F._none_or_dtype(src_mask),
            other_name="src_mask",
            target_type=src.dtype,
        )
        src_mask = F._canonical_mask(
            mask=src_mask,
            mask_name="src_mask",
            other_type=None,
            other_name="",
            target_type=src.dtype,
            check_other=False,
        )
        x = src
        if self.norm_first:
            x = x + self._sa_block(
                self.norm1(x),
                src_mask,
                src_key_padding_mask,
                block_mask=block_mask,
                is_causal=is_causal,
            )
            x = x + self._ff_block(self.norm2(x))
        else:
            x = self.norm1(
                x + self._sa_block(
                    x,
                    src_mask,
                    src_key_padding_mask,
                    block_mask=block_mask,
                    is_causal=is_causal,
                )
            )
            x = self.norm2(x + self._ff_block(x))
        return x

    def _sa_block(
        self,
        x: Tensor,
        attn_mask: Optional[Tensor],
        key_padding_mask: Optional[Tensor],
        block_mask=None,
        is_causal: bool = False,
    ) -> Tensor:
        x = self.self_attn(
            x,
            attn_mask=attn_mask,
            key_padding_mask=key_padding_mask,
            block_mask=block_mask,
            is_causal=is_causal,
        )
        return self.dropout1(x)

class CustomTransformerEncoder(nn.Module):
    """
    Custom implementation of pytorch's TransformerEncoder
    Source: https://pytorch.org/docs/stable/_modules/torch/nn/modules/transformer.html#TransformerEncoder
    """

    def __init__(
        self,
        encoder_layer,
        num_layers: int,
        norm: Optional[nn.Module] = None,
        cfg=None,
    ) -> None:
        super().__init__()

        self.layers = _get_clones(encoder_layer, num_layers)
        self.num_layers = num_layers
        self.norm = norm
        # Note: RoPE (pe) is now generated externally and passed to forward()
        # No need to create rotary_emb here anymore

    def forward(self, src, mask=None, src_key_padding_mask=None, block_mask=None, is_causal: Optional[bool] = False):
        # prepare masks
        src_key_padding_mask = F._canonical_mask(
            mask=src_key_padding_mask,
            mask_name="src_key_padding_mask",
            other_type=F._none_or_dtype(mask),
            other_name="mask",
            target_type=src.dtype,
        )
        mask = F._canonical_mask(
            mask=mask,
            mask_name="mask",
            other_type=None,
            other_name="",
            target_type=src.dtype,
            check_other=False,
        )

        output = src
        for mod in self.layers:
            output = mod(
                output,
                src_mask=mask,
                is_causal=is_causal,
                src_key_padding_mask=src_key_padding_mask,
                block_mask=block_mask,
            )

        if self.norm is not None:
            output = self.norm(output)
        return output

class CacheCustomTransformerEncoderLayer(CustomTransformerEncoderLayer):
    def forward(
        self,
        src: Tensor,
        src_mask: Optional[Tensor] = None,
        src_key_padding_mask: Optional[Tensor] = None,
        block_mask=None,
        is_causal: bool = False,
        cache=None,
    ):
        if self.training:

            return super().forward(
                src=src,
                src_mask=src_mask,
                src_key_padding_mask=src_key_padding_mask,
                block_mask=block_mask,
                is_causal=is_causal,
            )

        assert self.norm_first
        # assert rotary_emb is None

        src_key_padding_mask = F._canonical_mask(
            mask=src_key_padding_mask,
            mask_name="src_key_padding_mask",
            other_type=F._none_or_dtype(src_mask),
            other_name="src_mask",
            target_type=src.dtype,
        )
        src_mask = F._canonical_mask(
            mask=src_mask,
            mask_name="src_mask",
            other_type=None,
            other_name="",
            target_type=src.dtype,
            check_other=False,
        )

        new_len = src.size(1)
        attn_mask = None

        if new_len > 1 and src_mask is not None:
            attn_mask = src_mask[..., -new_len:, :]

        if new_len == 1:
            is_causal = False

        x = src
        x = x + self._sa_block(
            self.norm1(x),
            attn_mask,
            src_key_padding_mask,
            block_mask=block_mask,
            is_causal=is_causal,
            cache=cache,
        )
        x = x + self._ff_block(self.norm2(x))
        return x

    def _sa_block(
        self,
        x: Tensor,
        attn_mask: Optional[Tensor],
        key_padding_mask: Optional[Tensor],
        block_mask=None,
        is_causal: bool = False,
        cache=None,
    ) -> Tensor:
        x = self.self_attn(
            x,
            attn_mask=attn_mask,
            key_padding_mask=key_padding_mask,
            block_mask=block_mask,
            is_causal=is_causal,
            cache=cache,
        )
        return self.dropout1(x)

class CacheCustomTransformerEncoder(CustomTransformerEncoder):
    def forward(
        self,
        src,
        mask=None,
        src_key_padding_mask=None,
        block_mask=None,
        is_causal: Optional[bool] = False,
        cache: Optional[KVCache] = None,
    ):
        if self.training:
            if cache is not None:
                raise ValueError("cache should be None in training mode")

            return super().forward(
                src=src,
                mask=mask,
                src_key_padding_mask=src_key_padding_mask,
                block_mask=block_mask,
                is_causal=is_causal,
            )

        output = src

        for i, mod in enumerate(self.layers):
            cache.set_layer(i)
            output = mod(
                output,
                src_mask=mask,
                is_causal=is_causal,
                src_key_padding_mask=src_key_padding_mask,
                block_mask=block_mask,
                cache=cache,
            )

        if self.norm is not None:
            output = self.norm(output)

        return output

class GeGLU(nn.Module):
    def forward(self, x):
        x, gates = x.chunk(2, dim=-1)
        return x * F.gelu(gates)

class SwiGLU(nn.Module):
    def forward(self, x):
        x, gates = x.chunk(2, dim=-1)
        return x * F.silu(gates)

def get_activation(act="gelu"):
    match act:
        case "relu":
            return nn.ReLU
        case "gelu":
            return nn.GELU
            # return partial(nn.GELU, approximate="tanh")
        case "silu":
            return nn.SiLU
        case "tanh":
            return nn.Tanh
        case "geglu":
            return GeGLU
        case "swiglu":
            return SwiGLU
        case _:
            raise ValueError(f"Unknown activation function: {act}")

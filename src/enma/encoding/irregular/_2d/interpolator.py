import torch
import torch.nn as nn
from einops import rearrange, repeat, pack, unpack

from enma.encoding.irregular.utils import NeRFEncoding, PreNormCross, PreNorm, cache_fn, exists
from enma.encoding.irregular.attention import CrossAttention, Physics_Attention_Structured_Mesh_1D, Physics_Attention_Structured_Mesh_2D
from enma.encoding.irregular.ff import FeedForward

class Interpolator(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.use_norm = cfg.use_norm
        self.inner_image_size = cfg.inner_image_size
        self.start_latent_grid_size = cfg.start_latent_grid_size

        # Positional encodings
        self.pos_encoding_input = NeRFEncoding(
            num_freq=cfg.num_freq,
            max_freq_log2=cfg.max_freq,
            input_dim=2,
            base_freq=2,
            log_sampling=True,
            include_input=False,
            use_pi=True,
        )
        self.pos_encoding_output = NeRFEncoding(
            num_freq=cfg.num_freq,
            max_freq_log2=cfg.max_freq,
            input_dim=2,
            base_freq=2,
            log_sampling=True,
            include_input=False,
            use_pi=True,
        )

        # Regular latent grid and coordinates
        self.reg_grid = nn.Parameter(torch.zeros(cfg.flattened_inner_image_size, self.start_latent_grid_size))
        self.reg_coords = nn.Parameter(rearrange(self.make_grid2d(cfg.inner_image_size), '... D -> (...) D'), requires_grad=True)

        # Input projection
        self.lift_values = nn.Linear(cfg.num_channels, cfg.hidden_dim)

        # Encoder cross-attention
        self.encoder_cross_attend = nn.ModuleList([
            PreNormCross(
                self.start_latent_grid_size,
                CrossAttention(
                    query_dim=self.start_latent_grid_size,
                    key_dim=self.pos_encoding_input.out_dim,
                    value_dim=cfg.hidden_dim,
                    out_dim=cfg.hidden_dim,
                    heads=cfg.cross_heads,
                    dim_head=cfg.cross_dim_head,
                    alibi_heads=cfg.alibi_heads,
                ),
                k_dim=self.pos_encoding_input.out_dim,
                v_dim=cfg.hidden_dim,
            ),
            PreNorm(cfg.hidden_dim, FeedForward(cfg.hidden_dim)),
        ])

        # Feedforward factory
        make_latent_ff = cache_fn(lambda: PreNorm(cfg.hidden_dim, FeedForward(cfg.hidden_dim)))

        # Encoder layers
        self.encoder_layers = nn.ModuleList([
            nn.ModuleList([
                Physics_Attention_Structured_Mesh_2D(
                    cfg.hidden_dim,
                    heads=cfg.latent_heads,
                    dim_head=cfg.token_dim_head,
                    slice_num=cfg.slice_num,
                    alibi_heads=cfg.alibi_heads,
                ),
                make_latent_ff(_cache=cfg.weight_tie_layers),
            ]) for _ in range(cfg.depth)
        ])

        # Decoder layers
        self.decoder_layers = nn.ModuleList([
            nn.ModuleList([
                Physics_Attention_Structured_Mesh_2D(
                    cfg.hidden_dim,
                    heads=cfg.latent_heads,
                    dim_head=cfg.token_dim_head,
                    slice_num=cfg.slice_num,
                    alibi_heads=cfg.alibi_heads,
                ),
                make_latent_ff(_cache=cfg.weight_tie_layers),
            ]) for _ in range(cfg.depth)
        ])

        # Decoder cross-attention
        self.decoder_cross_attn = nn.ModuleList([
            PreNormCross(
                self.pos_encoding_output.out_dim,
                CrossAttention(
                    query_dim=self.pos_encoding_output.out_dim,
                    key_dim=cfg.hidden_dim,
                    value_dim=cfg.hidden_dim,
                    out_dim=cfg.hidden_dim,
                    heads=cfg.cross_heads,
                    dim_head=cfg.cross_dim_head,
                    alibi_heads=cfg.alibi_heads,
                ),
                k_dim=cfg.hidden_dim,
                v_dim=cfg.hidden_dim,
            ),
            PreNorm(cfg.hidden_dim, FeedForward(cfg.hidden_dim)),
        ])

        # Optional normalization and output projection
        if self.use_norm:
            self.norm = nn.LayerNorm(cfg.hidden_dim)
            self.act = nn.SiLU()

        self.to_u = nn.Linear(cfg.hidden_dim, cfg.num_channels)

    def encode(self, images, coords):
        b, *_ = images.shape

        x = repeat(self.reg_grid, "n d -> b n d", b=b)
        k = self.pos_encoding_input(coords)
        v = self.lift_values(images)

        q_coords = repeat(self.reg_coords, "... -> b ...", b=b)
        cross_attn, cross_ff = self.encoder_cross_attend

        x = cross_attn(x, k=k, v=v, q_coords=q_coords, kv_coords=coords)
        x = cross_ff(x) + x
        
        x = rearrange(x, 'B (X Y) C -> B X Y C', X=self.inner_image_size[0], Y=self.inner_image_size[1])

        for self_attn, self_ff in self.encoder_layers:
            if self.use_norm:
                x = self.act(self.norm(x))
            x = self_attn(x) + x
            x = self_ff(x) + x
        return x

    def decode(self, features, target_coords):
        b = features.shape[0]
        queries = self.pos_encoding_output(target_coords)
        x = features

        for self_attn, self_ff in self.decoder_layers:
            if self.use_norm:
                x = self.act(self.norm(x))
            x = self_attn(x) + x
            x = self_ff(x) + x

        cross_attn, cross_ff = self.decoder_cross_attn
        kv_coords = repeat(self.reg_coords, "... -> b ...", b=b)
        x = x.flatten(1, 2)

        x = cross_attn(queries, k=x, v=x, q_coords=target_coords, kv_coords=kv_coords)
        x = cross_ff(x) + x
        return self.to_u(x)

    def make_grid2d(self, ns):
        h, w = ns
        y, x = torch.meshgrid(
            torch.linspace(0, 1, h, device=self.reg_grid.device),
            torch.linspace(0, 1, w, device=self.reg_grid.device),
            indexing='ij'
        )
        return torch.stack((x, y), dim=-1)
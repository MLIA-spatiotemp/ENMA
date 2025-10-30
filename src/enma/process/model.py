import math
from typing import Optional

import torch
import torch.nn as nn

from enma.process.attention_utils import (
    CacheCustomTransformerEncoder,
    CacheCustomTransformerEncoderLayer,
    CustomTransformerEncoder,
    CustomTransformerEncoderLayer,
)
from enma.process.kv_cache import KVCache
from enma.process.mar_loss import FlowLoss, MaskEmbed
from enma.process.utils import (
    PatchEmbed1D,
    PatchEmbed2D,
    PosEmbed,
    PosEmbed2D,
    AdaLayerNorm,
    block_lower_triangular_mask,
    get_num_pred,
)


class ENMA(nn.Module):
    """
    Spatio-temporal transformer for autoregressive PDE forecasting.

    Handles both 1D (T, X) and 2D (T, X, Y) spatial layouts by switching between
    `PatchEmbed1D` and `PatchEmbed2D` depending on `num_tokens` dimensionality.
    """

    def __init__(self, cfg):
        super().__init__()

        self.cfg = cfg
        self.diffusion_batch_mul = cfg.model.diffusion_batch_mul

        norm_cls = nn.RMSNorm if cfg.model.norm == "rms" else nn.LayerNorm

        encoder_kwargs = dict(
            d_model=cfg.model.embed_dim,
            nhead=cfg.model.num_heads,
            dim_feedforward=cfg.model.dim_ffn,
            dropout=cfg.model.dropout,
            activation=cfg.model.activation,
            norm_first=cfg.model.norm_first,
            norm=norm_cls,
            rotary=cfg.model.rotary,
            qk_norm=cfg.model.qk_norm,
            flex_attn=cfg.model.flex_attn,
        )

        encoder_cls = CacheCustomTransformerEncoder if cfg.model.kv_cache else CustomTransformerEncoder
        encoder_layer_cls = CacheCustomTransformerEncoderLayer if cfg.model.kv_cache else CustomTransformerEncoderLayer

        self.transformer = encoder_cls(
            encoder_layer_cls(**encoder_kwargs),
            num_layers=cfg.model.depth,
            norm=norm_cls(cfg.model.embed_dim, eps=1e-5) if cfg.model.norm_first else None,
            cfg=cfg,
        )

        self.spatial_transformer = CustomTransformerEncoder(
            CustomTransformerEncoderLayer(**encoder_kwargs),
            num_layers=cfg.model.depth,
            norm=norm_cls(cfg.model.embed_dim, eps=1e-5) if cfg.model.norm_first else None,
            cfg=cfg,
        )

        # Determine dimensionality using num_tokens shape
        self.spatial_dims = len(cfg.model.num_tokens)
        num_tokens_per_dim = cfg.model.num_tokens

        if self.spatial_dims == 1:
            patch_size = cfg.model.patch_size[0]
            self.embedder = PatchEmbed1D(cfg.model.vae_embed_dim, cfg.model.embed_dim, patch_size)
            self.num_tokens = num_tokens_per_dim[0] // patch_size
            self.pos_embedding = PosEmbed(cfg.model.embed_dim, self.num_tokens)
            self.pos_embedding_s = PosEmbed(cfg.model.embed_dim, self.num_tokens)
            self.unpatchify_size = cfg.model.num_tokens if isinstance(cfg.model.num_tokens, int) else num_tokens_per_dim[0]
            input_multiplier = patch_size
        else:
            patch_size = cfg.model.patch_size
            self.embedder = PatchEmbed2D(cfg.model.vae_embed_dim, cfg.model.embed_dim, patch_size)
            self.num_tokens_x = num_tokens_per_dim[0] // patch_size[0]
            self.num_tokens_y = num_tokens_per_dim[1] // patch_size[1]
            self.num_tokens = self.num_tokens_x * self.num_tokens_y
            self.pos_embedding = PosEmbed2D(cfg.model.embed_dim, (self.num_tokens_x, self.num_tokens_y))
            self.pos_embedding_s = PosEmbed2D(cfg.model.embed_dim, (self.num_tokens_x, self.num_tokens_y))
            self.unpatchify_size = (cfg.model.num_tokens[0], cfg.model.num_tokens[1])
            input_multiplier = math.prod(patch_size)

        self.input_dim = cfg.model.vae_embed_dim * input_multiplier

        if cfg.model.temp_mixer_rank:
            self.mixer = AdaLayerNorm(cfg.model.embed_dim, max(cfg.model.temp_mixer_rank, 0), eps=None)
        else:
            self.mixer = nn.Identity()

        self.bos = nn.Parameter(torch.randn(1, 1, self.num_tokens, cfg.model.embed_dim))
        self.num_frames = (cfg.model.num_frames + 1) * (cfg.data.icl_train + 1)

        mask = block_lower_triangular_mask(self.num_tokens, self.num_frames, use_float=True)
        self.register_buffer("mask", mask, persistent=False)

        self.mask_embed = MaskEmbed(cfg.model.embed_dim)
        self.diffloss = FlowLoss(
            target_channels=self.input_dim,
            z_channels=cfg.model.embed_dim,
            width=cfg.model.diffloss_w,
            depth=cfg.model.diffloss_d,
        )

    def forward(self, mode: str, **kwargs):
        """
        Dispatch entry point used by the training loop.
        """
        if mode == "fwd":
            return self.fwd(**kwargs)
        if mode == "generate":
            return self.generate(**kwargs)
        raise ValueError(f"Unknown mode: {mode}")

    def forward_loss(self, z: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """
        Apply diffusion loss on the flattened sequence.
        """
        bs, seq_len, _ = target.shape
        target = target.reshape(bs * seq_len, -1).repeat(self.diffusion_batch_mul, 1)
        z = z.reshape(bs * seq_len, -1).repeat(self.diffusion_batch_mul, 1)
        mask = mask.reshape(bs * seq_len).repeat(self.diffusion_batch_mul)
        return self.diffloss(z=z, target=target, mask=mask)

    def add_spatial_pos(self, tokens: torch.Tensor, pos_embed) -> torch.Tensor:
        """
        Add cached positional embedding that matches flattened spatial tokens.
        """
        return tokens + pos_embed.get_space_embed(tokens.device, tokens.dtype).squeeze(0)

    def fwd(self, z: torch.Tensor, gd_truth_z: torch.Tensor, **_) -> torch.Tensor:
        """
        Forward pass used during training.
        """
        bs, time_steps, *_ = z.shape

        frame_tokens = self.embedder(z)
        temporal_tokens = torch.cat([self.bos.repeat(bs, 1, 1, 1), frame_tokens[:, :-1]], dim=1)
        temporal_tokens = self.add_spatial_pos(temporal_tokens, self.pos_embedding).flatten(1, 2)

        mask = self.mask[: temporal_tokens.size(1), : temporal_tokens.size(1)]
        context = self.transformer(temporal_tokens, mask=mask)

        if not isinstance(self.mixer, nn.Identity) and time_steps > 1:
            context = context.view(bs, time_steps, -1, context.size(-1))
            head, tail = context.split([1, time_steps - 1], dim=1)
            context = torch.cat([head, self.mixer(head, tail)], dim=1)
        
        context = context.flatten(0, 1)
        frame_tokens = frame_tokens.flatten(0, 1)
        
        masked_tokens = self.add_spatial_pos(self.mask_embed(frame_tokens), self.pos_embedding_s)
        spatial_tokens = torch.cat([context, masked_tokens], dim=1)
        spatial_out = self.spatial_transformer(spatial_tokens)[:, -self.num_tokens :]

        target_tokens = self.embedder.patchify(gd_truth_z).flatten(0, 1)
        return self.forward_loss(spatial_out, target_tokens, self.mask_embed.mask)

    def reset_mask_embed(self):
        self.mask_embed.mask = None
        self.mask_embed.pred_ids = None

    def generate_spatial(
        self,
        x: torch.Tensor,
        context: torch.Tensor,
        num_iter: int = 3,
        temperature: float = 1.0,
        schedule_type: str = "cosine",
    ) -> torch.Tensor:
        """
        Autoregressively reconstruct spatial tokens for a single frame.
        """
        self.reset_mask_embed()

        bs, *_ = x.shape
        tokens_schedule = get_num_pred(self.num_tokens, num_iter, device=x.device, schedule_type=schedule_type)
        z_full = torch.zeros(bs, self.num_tokens, self.input_dim, device=x.device)

        pos_embed = self.pos_embedding_s.get_space_embed(x.device, x.dtype).squeeze(0)

        for num_preds in tokens_schedule:
            masked = self.mask_embed(self.embedder(x))
            pred_mask = self.mask_embed.get_pred_mask(num_preds).squeeze(-1)

            spatial_tokens = masked + pos_embed
            spatial_tokens = torch.cat([context, spatial_tokens], dim=1)
            spatial_tokens = self.spatial_transformer(spatial_tokens)[:, -self.num_tokens :]

            predicted = spatial_tokens[pred_mask.nonzero(as_tuple=True)]
            sampled = self.diffloss.sample(
                predicted,
                num_sample_steps=self.cfg.model.num_sample_steps,
                temperature=temperature,
            )
            z_full[pred_mask.nonzero(as_tuple=True)] = sampled

            x = self.embedder.unpatchify(z_full, self.unpatchify_size)

        return x

    @torch.compiler.disable()
    def generate(
        self,
        z: torch.Tensor,
        t: torch.Tensor,
        input_len: int,
        temperature: float = 1.0,
        schedule: str = "cosine",
        **_,
    ) -> torch.Tensor:
        """
        Autoregressive rollout conditioned on the first `input_len` frames.
        """
        bs, _, *spatial_dims, channels = z.shape
        total_steps = t.size(1)
        forecast_steps = total_steps - input_len

        if len(spatial_dims) == 2:
            outputs = torch.zeros(
                bs,
                total_steps,
                self.cfg.model.num_tokens[0],
                self.cfg.model.num_tokens[1],
                channels,
                dtype=z.dtype,
                device=z.device,
            )
            latent_frame = torch.zeros_like(outputs[:, 0])
        else:
            outputs = torch.zeros(
                bs,
                total_steps,
                self.cfg.model.num_tokens,
                channels,
                dtype=z.dtype,
                device=z.device,
            )
            latent_frame = torch.zeros_like(outputs[:, 0])

        outputs[:, :input_len] = z

        cache: Optional[KVCache] = None
        if self.cfg.model.kv_cache:
            cache = KVCache(
                self.cfg.model.depth,
                bs,
                20000,
                self.cfg.model.num_heads,
                self.cfg.model.embed_dim // self.cfg.model.num_heads,
            )

        embeddings = self.embedder(z)
        bos = self.bos.repeat(bs, 1, 1, 1)
        embeddings = torch.cat([bos, embeddings], dim=1)

        spatial_embed = self.pos_embedding.get_space_embed(z.device, z.dtype).squeeze(0)

        pos = input_len
        cond_tokens = None

        for step in range(forecast_steps):
            use_cache = self.cfg.model.kv_cache and step > 0

            if use_cache:
                embeddings = self.embedder(outputs[:, pos - 1 : pos])

            tokens = embeddings + spatial_embed
            tokens = tokens.flatten(1, 2)

            mask = None if use_cache else self.mask[: tokens.size(1), : tokens.size(1)]

            if self.cfg.model.kv_cache:
                transformer_out = self.transformer(tokens, mask, cache=cache)
                if not use_cache:
                    cond_tokens = transformer_out[:, :self.num_tokens]
            else:
                transformer_out = self.transformer(tokens, mask)
                cond_tokens = transformer_out[:, :self.num_tokens]

            next_context = transformer_out[:, -self.num_tokens :]

            if not isinstance(self.mixer, nn.Identity):
                next_context = self.mixer(cond_tokens, next_context)

            generated = self.generate_spatial(
                latent_frame,
                next_context,
                num_iter=self.cfg.model.num_iter,
                temperature=temperature,
                schedule_type=schedule,
            )
            outputs[:, pos : pos + 1] = generated.unsqueeze(1)
            pos += 1

        return outputs

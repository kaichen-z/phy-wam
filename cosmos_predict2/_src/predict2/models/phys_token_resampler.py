# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import torch
import torch.nn.functional as F
from torch import nn


NUM_PHYS_DECODER_LAYERS = 28


class PhysTokenRMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        normed = x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return normed * self.weight


class GQATemporalCrossAttention(nn.Module):
    def __init__(self, hidden_size: int, num_attention_heads: int, num_key_value_heads: int) -> None:
        super().__init__()
        if hidden_size % num_attention_heads != 0:
            raise ValueError(
                f"hidden_size={hidden_size} must be divisible by num_attention_heads={num_attention_heads}"
            )
        if num_attention_heads % num_key_value_heads != 0:
            raise ValueError(
                "num_attention_heads must be divisible by num_key_value_heads, got "
                f"{num_attention_heads} and {num_key_value_heads}"
            )
        self.hidden_size = hidden_size
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads
        self.num_key_value_groups = num_attention_heads // num_key_value_heads
        self.head_dim = hidden_size // num_attention_heads

        kv_dim = num_key_value_heads * self.head_dim
        self.q_norm = PhysTokenRMSNorm(hidden_size)
        self.k_norm = PhysTokenRMSNorm(hidden_size)
        self.q_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.k_proj = nn.Linear(hidden_size, kv_dim, bias=False)
        self.v_proj = nn.Linear(hidden_size, kv_dim, bias=False)
        self.o_proj = nn.Linear(hidden_size, hidden_size, bias=False)

    def forward(self, query: torch.Tensor, key_value: torch.Tensor) -> torch.Tensor:
        batch_size, query_len, _ = query.shape
        _, key_value_len, _ = key_value.shape

        q = self.q_proj(self.q_norm(query))
        k = self.k_proj(self.k_norm(key_value))
        v = self.v_proj(key_value)

        q = q.view(batch_size, query_len, self.num_attention_heads, self.head_dim).transpose(1, 2)
        k = k.view(batch_size, key_value_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)
        v = v.view(batch_size, key_value_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)

        if self.num_key_value_groups > 1:
            k = k.repeat_interleave(self.num_key_value_groups, dim=1)
            v = v.repeat_interleave(self.num_key_value_groups, dim=1)

        attended = F.scaled_dot_product_attention(q, k, v)
        attended = attended.transpose(1, 2).contiguous().view(batch_size, query_len, self.hidden_size)
        return self.o_proj(attended)


class LayerMixer(nn.Module):
    def __init__(self, layer_mixer_ratio: int) -> None:
        super().__init__()
        hidden_layers = NUM_PHYS_DECODER_LAYERS * layer_mixer_ratio
        self.norm = PhysTokenRMSNorm(NUM_PHYS_DECODER_LAYERS)
        self.net = nn.Sequential(
            nn.Linear(NUM_PHYS_DECODER_LAYERS, hidden_layers),
            nn.GELU(),
            nn.Linear(hidden_layers, NUM_PHYS_DECODER_LAYERS),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mixed = x.permute(0, 2, 3, 1)
        mixed = mixed + self.net(self.norm(mixed))
        return mixed.permute(0, 3, 1, 2).contiguous()


class PhysTokenResamplerBlock(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        num_attention_heads: int,
        num_key_value_heads: int,
        layer_mixer_ratio: int,
    ) -> None:
        super().__init__()
        self.cross_attn = GQATemporalCrossAttention(
            hidden_size=hidden_size,
            num_attention_heads=num_attention_heads,
            num_key_value_heads=num_key_value_heads,
        )
        self.layer_mixer = LayerMixer(layer_mixer_ratio=layer_mixer_ratio)

    def forward(self, latents: torch.Tensor, inputs: torch.Tensor) -> torch.Tensor:
        batch_size, num_layers, num_latents, hidden_size = latents.shape
        _, _, token_len, _ = inputs.shape

        query = latents.reshape(batch_size * num_layers, num_latents, hidden_size)
        key_value = inputs.reshape(batch_size * num_layers, token_len, hidden_size)
        attended = self.cross_attn(query, key_value)
        attended = attended.view(batch_size, num_layers, num_latents, hidden_size)

        latents = latents + attended
        return self.layer_mixer(latents)


class PhysTokenResampler(nn.Module):
    def __init__(
        self,
        num_latents: int = 64,
        num_layers: int = 2,
        hidden_size: int = 3584,
        num_attention_heads: int = 28,
        num_key_value_heads: int = 4,
        layer_mixer_ratio: int = 4,
        zero_init_output: bool = False,
    ) -> None:
        super().__init__()
        self.num_latents = num_latents
        self.hidden_size = hidden_size
        self.output_dim = NUM_PHYS_DECODER_LAYERS * hidden_size
        self.zero_init_output = zero_init_output
        self.latent_queries = nn.Parameter(
            torch.randn(NUM_PHYS_DECODER_LAYERS, num_latents, hidden_size) * 0.02
        )
        self.layers = nn.ModuleList(
            [
                PhysTokenResamplerBlock(
                    hidden_size=hidden_size,
                    num_attention_heads=num_attention_heads,
                    num_key_value_heads=num_key_value_heads,
                    layer_mixer_ratio=layer_mixer_ratio,
                )
                for _ in range(num_layers)
            ]
        )

        if zero_init_output:
            # Zero-start the resampler so its initial contribution is exactly zero
            # while preserving the [B, num_latents, 28 * hidden_size] output shape.
            # With zeroed latent queries the initial latents are zero, and zeroing
            # each cross-attention output projection forces every block's attention
            # contribution to zero (no bias on o_proj), so the full output is zero.
            nn.init.zeros_(self.latent_queries)
            for block in self.layers:
                nn.init.zeros_(block.cross_attn.o_proj.weight)

    def _normalize_inputs(self, decoder_states_all_layers: torch.Tensor) -> torch.Tensor:
        if decoder_states_all_layers.ndim == 3:
            decoder_states_all_layers = decoder_states_all_layers.unsqueeze(0)
        if decoder_states_all_layers.ndim != 4:
            raise RuntimeError(
                "PhysToken all-layer resampler expects input shape [28, T_len, hidden] "
                "or [B, 28, T_len, hidden], got "
                f"{tuple(decoder_states_all_layers.shape)}"
            )
        if decoder_states_all_layers.shape[1] != NUM_PHYS_DECODER_LAYERS:
            raise RuntimeError(
                f"PhysToken all-layer resampler expected 28 decoder layers, "
                f"got {decoder_states_all_layers.shape[1]}"
            )
        if decoder_states_all_layers.shape[-1] != self.hidden_size:
            raise RuntimeError(
                f"PhysToken all-layer resampler expected hidden size {self.hidden_size}, "
                f"got {decoder_states_all_layers.shape[-1]}"
            )
        return decoder_states_all_layers

    def forward(self, decoder_states_all_layers: torch.Tensor) -> torch.Tensor:
        inputs = self._normalize_inputs(decoder_states_all_layers)
        batch_size = inputs.shape[0]
        latents = self.latent_queries.unsqueeze(0).expand(batch_size, -1, -1, -1)
        for layer in self.layers:
            latents = layer(latents, inputs)
        return latents.permute(0, 2, 1, 3).contiguous().view(batch_size, self.num_latents, self.output_dim)

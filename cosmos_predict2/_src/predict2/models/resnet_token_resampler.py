# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import torch
from torch import nn

from cosmos_predict2._src.predict2.models.phys_token_resampler import (
    GQATemporalCrossAttention,
    PhysTokenRMSNorm,
)


class ResNetTokenResamplerBlock(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        num_attention_heads: int,
        num_key_value_heads: int,
        mlp_ratio: int,
    ) -> None:
        super().__init__()
        self.cross_attn = GQATemporalCrossAttention(
            hidden_size=hidden_size,
            num_attention_heads=num_attention_heads,
            num_key_value_heads=num_key_value_heads,
        )
        self.mlp = nn.Sequential(
            PhysTokenRMSNorm(hidden_size),
            nn.Linear(hidden_size, hidden_size * mlp_ratio),
            nn.GELU(),
            nn.Linear(hidden_size * mlp_ratio, hidden_size),
        )
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, latents: torch.Tensor, inputs: torch.Tensor) -> torch.Tensor:
        latents = latents + self.cross_attn(latents, inputs)
        return latents + self.mlp(latents)


class ResNetTokenResampler(nn.Module):
    """Resample foreground-focused ResNet visual tokens into fixed-length context tokens."""

    def __init__(
        self,
        num_latents: int = 64,
        num_layers: int = 2,
        hidden_size: int = 1024,
        num_attention_heads: int = 16,
        num_key_value_heads: int = 4,
        mlp_ratio: int = 4,
        zero_init_output: bool = False,
    ) -> None:
        super().__init__()
        self.num_latents = num_latents
        self.hidden_size = hidden_size
        self.zero_init_output = zero_init_output
        self.latent_queries = nn.Parameter(torch.randn(num_latents, hidden_size) * 0.02)
        self.layers = nn.ModuleList(
            [
                ResNetTokenResamplerBlock(
                    hidden_size=hidden_size,
                    num_attention_heads=num_attention_heads,
                    num_key_value_heads=num_key_value_heads,
                    mlp_ratio=mlp_ratio,
                )
                for _ in range(num_layers)
            ]
        )
        self.output_norm = PhysTokenRMSNorm(hidden_size)
        self.output_proj = nn.Linear(hidden_size, hidden_size)
        if zero_init_output:
            nn.init.zeros_(self.output_proj.weight)
            nn.init.zeros_(self.output_proj.bias)

    def _normalize_inputs(self, resnet_tokens: torch.Tensor) -> torch.Tensor:
        if resnet_tokens.ndim != 3:
            raise RuntimeError(
                f"ResNetTokenResampler expects input shape [B, T_len, hidden], got {tuple(resnet_tokens.shape)}"
            )
        if resnet_tokens.shape[-1] != self.hidden_size:
            raise RuntimeError(
                f"ResNetTokenResampler expected hidden size {self.hidden_size}, got {resnet_tokens.shape[-1]}"
            )
        return resnet_tokens

    def forward(self, resnet_tokens: torch.Tensor) -> torch.Tensor:
        inputs = self._normalize_inputs(resnet_tokens)
        batch_size = inputs.shape[0]
        latents = self.latent_queries.unsqueeze(0).expand(batch_size, -1, -1)
        for layer in self.layers:
            latents = layer(latents, inputs)
        return self.output_proj(self.output_norm(latents))

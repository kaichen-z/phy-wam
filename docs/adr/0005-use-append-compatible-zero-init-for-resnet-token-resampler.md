# Use Append-Compatible Zero-Init for ResNet Token Resampler

## Status

Accepted

## Context

The ResNet PhysToken ablation should test whether SAM3 foreground-focused RGB evidence helps Cosmos when the PhysX-Omni/Base-Qwen VLM path is removed. The encoder is a frozen pretrained torchvision ResNet-18. It reads the same raw first-frame image source as the PhysToken path, applies SAM3 background removal, uses legacy square resize to 512x512, extracts the two ResNet layer4 block feature maps, concatenates them to 1024 channels, and flattens the 16x16 spatial grid into 256 visual tokens.

Those visual tokens are not Qwen decoder states, so they should not be pushed through the PhysToken Resampler Branch or appended in the raw 100352-wide Reason1 cross-attention space.

## Decision

Add a separate ResNet Token Resampler. It uses learned 1024-wide latent queries to attend to the 256 ResNet visual tokens and emits 64 tokens with the projected DiT context width. The model appends these tokens after `crossattn_proj`, alongside the projected text context.

Initialize the ResNet Token Resampler output projection to zero. This gives a ControlNet-inspired zero-start connector while preserving the append-only conditioning interface and keeping Cosmos, Reason1, and ResNet-18 frozen. The only trainable parameters in the experiment are `resnet_token_resampler.*`.

## Consequences

This is append-compatible zero-init, not a strict no-op at step zero. Even zero-valued appended tokens change the cross-attention sequence length and therefore can affect the attention softmax denominator. That is accepted for this ablation because the design avoids pretending ResNet features are VLM decoder states and keeps the experimental question narrow: whether foreground-focused ResNet visual tokens improve performance when added as projected cross-attention context.

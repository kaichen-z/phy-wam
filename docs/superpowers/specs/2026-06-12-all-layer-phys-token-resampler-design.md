# All-Layer PhysToken Resampler Design

## Context

PhysToken injection should treat PhysTokens as part of the Reason1 full-concat raw cross-attention space. Reason1 full-concat embeddings use 28 Qwen2.5-VL decoder-layer states at hidden size 3584, flattened to width 100352. The new resampler should therefore consume PhysX-Omni all-layer generated-token decoder states and emit fixed-length PhysTokens shaped `[B, 64, 100352]`.

The design keeps the final injected token count fixed at 64. It avoids dense operations over the flattened 100352-dimensional space and preserves the all-layer structure internally.

## Goals

- Consume all-layer PhysX-Omni decoder states shaped `[B, 28, T_len, 3584]`.
- Emit fixed PhysToken outputs shaped `[B, 64, 100352]`.
- Align the output with Reason1 full-concat raw cross-attention context.
- Avoid a large config surface; only expose the core model dimensions already agreed on.
- Keep the first implementation small enough to evaluate the all-layer input hypothesis.

## Non-Goals

- Do not inject variable-length `[B, T_len, 100352]` PhysTokens.
- Do not run dense Transformer blocks over flattened 100352-dimensional tokens.
- Do not add a separate injection point after `crossattn_proj`.
- Do not make attention sharing, query style, normalization style, or initialization strategy separate user-facing config options in the first version.

## Public Configuration

The first version should expose only these fields:

```text
num_latents = 64
num_layers = 2
hidden_size = 3584
num_attention_heads = 28
num_key_value_heads = 4
layer_mixer_ratio = 4
```

Other choices are part of the class contract, not separate config names.

## Architecture

The resampler uses layer-specific learned queries and shared temporal cross-attention blocks.

```text
decoder_states_all_layers: [B, 28, T_len, 3584]
learned_queries:           [28, 64, 3584]

block x 2:
  shared GQA temporal cross-attention over T_len
  residual update
  residual layer mixer over the 28-layer axis

output:
  [B, 28, 64, 3584]
  -> [B, 64, 28, 3584]
  -> [B, 64, 100352]
```

The 28 Qwen layer slots have distinct learned queries. The attention weights are shared across those 28 layer slots to control parameter count and make the first experiment primarily test all-layer input, not a large layer-specific resampler.

## Temporal Cross-Attention

Each residual block applies the same GQA cross-attention module to every Qwen layer slot. Implementation should fold the layer axis into the batch axis rather than loop in Python:

```text
q:  [B, 28, 64, 3584]    -> [B * 28, 64, 3584]
kv: [B, 28, T_len, 3584] -> [B * 28, T_len, 3584]
out:                     -> [B, 28, 64, 3584]
```

Inside the attention module:

- apply RMSNorm to query and key inputs;
- use GQA with `num_attention_heads = 28` and `num_key_value_heads = 4`;
- use `head_dim = hidden_size / num_attention_heads = 128`;
- project back to `hidden_size = 3584`;
- apply the result through a residual connection.

This attention head count is feature-head structure inside each 3584-wide layer state. It is not the same as the 28 Qwen decoder-layer slots.

## Layer Mixer

After temporal cross-attention in each block, apply a lightweight residual MLP across the 28-layer axis:

```text
x: [B, 28, 64, 3584]
y = x.permute(0, 2, 3, 1)     # [B, 64, 3584, 28]
y = y + MLP(norm(y))          # Linear(28, 112), GELU, Linear(112, 28)
x = y.permute(0, 3, 1, 2)     # [B, 28, 64, 3584]
```

The second linear in the mixer should be zero-initialized so the block starts close to independent per-layer temporal resampling and learns cross-layer mixing gradually.

## Data Flow

The dataset already stores `decoder_states_all_layers` in the offline PhysToken cache for new cache files. The model path should prefer all-layer states for this resampler. Legacy final-layer-only caches are not valid input for this all-layer resampler unless an explicit fallback is added later.

The resampler output should be appended to the existing raw cross-attention context:

```text
condition.crossattn_emb: [B, 512, 100352]
phys_tokens:            [B, 64, 100352]
combined:               [B, 576, 100352]
```

The existing network `crossattn_proj` then projects the combined context into the DiT hidden width.

## Error Handling

The resampler should fail early if the input does not have the expected all-layer shape:

- rank must be 3 or 4, with batch inserted for rank-3 cache tensors;
- layer count must be 28;
- hidden size must be 3584;
- output width must be 100352 after reshape.

If all-layer states are missing from a training sample, the all-layer configuration should raise a clear error rather than silently falling back to final-layer states.

## Testing

Add focused tests for:

- `[28, T_len, 3584]` input becomes `[1, 64, 100352]`;
- `[B, 28, T_len, 3584]` input becomes `[B, 64, 100352]`;
- variable `T_len` values work without changing output length;
- invalid layer count or hidden size raises a clear error;
- zero-initialized mixer preserves the expected initial residual behavior;
- integration appends all-layer PhysTokens to `[B, 512, 100352]` as `[B, 576, 100352]`.

## Open Follow-Up

After the first experiment, possible extensions are layer-specific attention weights, deeper blocks, or stronger layer mixing. These are intentionally not part of the first design.

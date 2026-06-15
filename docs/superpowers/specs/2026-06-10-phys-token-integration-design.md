# PhysToken Integration Design

## Goal

Inject implicit PhysX-Omni physical priors into the Cosmos Predict2.5 GR00T LoRA workflow by appending learned PhysTokens to the existing T5 cross-attention context.

## Non-Goals

- Do not condition Cosmos on parsed PhysX-Omni JSON or explicit physical-attribute fields.
- Do not run PhysX-Omni/Qwen inside the Cosmos training loop.
- Do not modify DiT block internals or self-attention KV paths.
- Do not add PhysToken type, position, or segment embeddings in the first version.
- Do not support padded multi-sample PhysToken batches in the first version.

## PhysToken Source

PhysTokens are derived from PhysX-Omni's Qwen-VL `basic_info` generation stage. The source states are the generated-token portion of the final decoder layer before the generated physical description becomes text.

The cache generator extracts only the generated portion:

```text
generated_token_ids = output_ids[input_len:]
decoder_states = final_layer_hidden_states_for_generated_tokens
```

Prompt tokens, image tokens, `coord_*` voxel-generation states, TRELLIS features, parsed JSON fields, URDF, and MJCF outputs are outside the first-version PhysToken definition.

## Offline Cache

PhysToken source states are generated offline from the first frame of each GR00T training video. The first frame is processed using the PhysX-Omni input distribution, not the Cosmos training resize:

```text
first video frame -> PIL image -> resize to 512x512 -> RGB
```

Cache files are saved under the dataset directory:

```text
{dataset_dir}/phys_cache/{basename}.pt
```

The cache key is the video basename:

```text
videos/{basename}.mp4
phys_cache/{basename}.pt
```

Each cache file uses this fixed schema:

```python
{
    "decoder_states": torch.Tensor,       # [T_gen, D_qwen]
    "generated_token_ids": torch.Tensor,  # [T_gen]
    "generated_text": str,
    "frame_index": 0,
    "source_video": str,
}
```

`decoder_states` keeps the actual PhysX-Omni/Qwen inference dtype and is not converted to `float32`. `generated_token_ids` and `generated_text` are saved only for traceability.

The cache generation script:

- Reads `dataset_dir/videos/*.mp4`.
- Uses the PhysX-Omni `basic_info` prompt.
- Uses deterministic generation matching the demo: `do_sample=False`, `temperature=0`, `max_length=32768`.
- Uses `return_dict_in_generate=True` and `output_hidden_states=True`.
- Skips existing cache files by default.
- Supports `--overwrite`.
- Supports `--limit` for smoke tests.
- Writes failures to `dataset_dir/phys_cache_failed.jsonl`.
- Does not implement distributed sharding in the first version.

## Dataset Contract

`VideoDataset` keeps its original behavior by default:

```python
phys_cache_dir: Optional[str] = None
```

Behavior:

```text
phys_cache_dir is None:
  keep original Cosmos dataset behavior

phys_cache_dir is not None:
  resolve relative paths against dataset_dir
  filter missing-cache samples during initialization
  log skipped samples
  load phys_cache/{basename}.pt in __getitem__
  return data["phys_decoder_states"]
```

The first training path assumes per-replica `batch_size=1`, matching the current GR00T LoRA experiment. Variable-length `T_gen` states are not padded. Implementation comments should make this assumption explicit. No runtime batch-size handling or fallback is required.

If `use_phys_token=True` but the batch does not contain `phys_decoder_states`, the code may naturally raise `KeyError`.

## Resampler

The PhysToken resampler is a trainable model-side module, not part of the conditioner. The conditioner remains frozen and parameter-free.

The resampler must be registered as a child module of the Cosmos denoising network (`self.net`) before optimizer construction, so existing optimizer and checkpoint paths include it with the LoRA parameters.

The resampler input and output are:

```text
input:  phys_decoder_states [T_gen, D_qwen] or [1, T_gen, D_qwen]
output: phys_tokens [1, 64, 1024]
```

First-version architecture:

```text
input projection: D_qwen -> 1024
learned latent queries: 64 tokens
Perceiver-style latent cross-attention layers: 2
attention heads: 8
mlp_ratio: 4
dropout: 0.0
final output projection: 1024 -> 1024
```

Initialization:

```text
latent queries: normal initialization
internal layers: normal initialization
final output projection: zero initialization
```

Zero-initializing only the final output projection keeps the initial PhysToken output effectively zero while preserving latent slot diversity.

`D_qwen` is written into `model.config.phys_token_config.input_dim`. The value must be confirmed from the actual PhysX-Omni/Qwen checkpoint config before running the experiment.

The first version does not add PhysToken type embeddings, positional embeddings, or T5/PhysToken segment embeddings.

The optimizer uses a separate `phys_token_resampler` parameter group with the same learning rate and weight decay as the LoRA parameters in the first version. The scheduler must apply the same schedule to all optimizer parameter groups.

## Injection Path

Injection happens after the conditioner produces `crossattn_emb` and before DiT forward. DiT block internals are unchanged.

```python
t5_crossattn_emb = condition.crossattn_emb          # [B, 512, 1024]
phys_tokens = phys_resampler(phys_decoder_states)   # [B, 64, 1024]
condition_kwargs = condition.to_dict(skip_underscore=False)
condition_kwargs["crossattn_emb"] = torch.cat(
    [t5_crossattn_emb, phys_tokens],
    dim=1,
)                                                  # [B, 576, 1024]
condition = type(condition)(**condition_kwargs)
```

Cosmos condition objects are frozen dataclasses, so implementation must return a new condition object with the concatenated `crossattn_emb`; it must not mutate `condition.crossattn_emb` in place.

The same cache-backed injection path applies to training, validation/sample callbacks, and offline inference. Cosmos inference does not run online PhysX-Omni in the first version. In CFG sampling, inject the same PhysTokens into both the conditioned and unconditioned branches so guidance amplifies text-conditioning differences rather than the physical-prior segment itself.

## Experiment Boundary

Add a new GR00T LoRA experiment instead of modifying the existing blog-aligned baseline:

```text
predict2_lora_training_2b_groot_gr1_480_phys_token
```

Job name:

```text
2b_groot_gr1_480_phys_token
```

The PhysToken experiment sets:

```text
phys_cache_dir="phys_cache"
model.config.use_phys_token=True
model.config.phys_token_config.input_dim = confirmed Qwen hidden size
model.config.phys_token_config.num_latents = 64
model.config.phys_token_config.d_model = 1024
```

Trainable parameters:

```text
Cosmos LoRA parameters
PhysToken resampler parameters
```

Frozen components:

```text
Cosmos base DiT weights, except LoRA adapters
PhysX-Omni/Qwen
T5 encoder / conditioner
```

Checkpoints should include LoRA weights and PhysToken resampler weights. Offline cache files remain dataset artifacts and are not stored inside model checkpoints.

## Future Extensions

Future experiments can test:

- PhysToken type embeddings to mark the appended context segment.
- PhysToken positional embeddings over the 64 latent slots.
- Separate segment embeddings for T5 text context and PhysToken physical-prior context.
- Layer-wise or multi-layer Qwen decoder-state extraction.
- Fixed-length prompt-side image tokens as an additional conditioning source.
- TRELLIS/DINO image-conditioning features as a separate ablation.
- Padded or ragged batching for per-replica batch sizes greater than 1.

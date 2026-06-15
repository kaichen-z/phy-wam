# PhysToken-Only Training Design

## Status

Approved for implementation planning on 2026-06-15.

## Background

The GR1 PhysToken experiments originally trained the PhysToken Resampler Branch together with Cosmos LoRA adapters. That joint training path disturbed the Cosmos video generator parameter distribution and caused generated video quality to collapse. The replacement strategy is PhysToken-Only Training: keep the Cosmos video generator frozen, do not create Cosmos LoRA or DoRA adapters, and train only the PhysToken Resampler Branch.

This decision is recorded in `docs/adr/0001-use-phystoken-only-training-after-joint-lora-instability.md`. Domain terms are recorded in `CONTEXT.md`.

## Goals

- Add a new independent GR1 experiment for PhysToken-only training.
- Preserve raw-space PhysToken Injection: resampled PhysTokens are appended to the Reason1 raw cross-attention context before the existing `crossattn_proj`.
- Make the trainable boundary explicit and verifiable: only `phys_token_resampler.*` parameters may require gradients.
- Keep the Cosmos video generator loaded from the same Post-Trained Starting Checkpoint used by the prior GR1 experiments.
- Initialize the PhysToken branch with a ControlNet-inspired zero-start connector so the frozen Cosmos generator is not immediately hit by a large random conditioning branch.
- Add tests that fail if the experiment silently re-enables Cosmos LoRA, trains the DiT, skips raw-space injection, or loses the PhysToken branch from optimizer/checkpoint behavior.

## Non-Goals

- Do not replace raw-space token append with self-attention KV injection, post-projection append, explicit JSON conditioning, or a learnable gate.
- Do not modify the existing joint PhysToken/Cosmos LoRA experiment in place. It remains available as a historical baseline and failed direction.
- Do not change the Offline PhysToken Cache contract.
- Do not change the Reason1 embedding cache path or the fixed two-frame conditioning setup.
- Do not introduce online PhysX-Omni inference during Cosmos training.

## Proposed Approach

Use a ControlNet-inspired zero-start connector adapted to token append conditioning.

ControlNet's transferable idea is a locked production backbone plus a zero-initialized control connection that grows from zero during training. In this repository's third-party ControlNet-style code, control outputs are produced through zero-initialized projection modules before being injected back into the frozen/main path. PhysToken Injection differs because it appends cross-attention tokens rather than adding residual features at each block. Therefore, zero-start here is a low-disturbance start, not a strict mathematical no-op: even zero-valued PhysTokens add attention positions, and `crossattn_proj` has bias.

The implementation should keep that distinction explicit. The PhysToken branch should start with zero output from the final connector within dtype tolerance, avoid a learnable gate, and include a startup validation comparing disabled injection against zero-start injection.

## Architecture

### Experiment Configuration

Create a new registered experiment named `predict2_phystoken_only_training_2b_groot_gr1_480`.

The experiment uses:

- `job.group = "phystoken_only"`
- `job.name = "2b_groot_gr1_480_phystoken_only"`
- `use_lora = False`
- `use_dora = False`
- `use_phys_token = True`
- `train_only_phys_token = True`
- the existing GR1 PhysToken dataloader with `phys_cache_dir = "phys_cache"` and `text_embeddings_cache_dir = "reason1_embeddings"`
- the same Post-Trained Starting Checkpoint as the previous GR1 LoRA and GR1 PhysToken experiments

The old `predict2_lora_training_2b_groot_gr1_480_phys_token` experiment should stay registered, but documentation should identify it as the joint training baseline rather than the recommended PhysToken strategy.

### Model Configuration

Add an explicit `train_only_phys_token` boolean to `Text2WorldModelRectifiedFlowConfig`, defaulting to `False`.

When `train_only_phys_token` is `True`, model setup must:

- require `use_phys_token = True`
- reject `use_lora = True` or `use_dora = True`
- instantiate `phys_token_resampler`
- freeze `self.net`
- leave `self.phys_token_resampler` trainable
- assert before optimizer construction that every trainable parameter name starts with `phys_token_resampler.`

This explicit switch avoids interpreting `use_lora = False` as a freeze policy. Without the switch, the base DiT can remain trainable and enter the optimizer.

### PhysToken Branch Initialization

Update `PhysTokenResampler` to support a ControlNet-inspired zero-start output connector.

The branch may keep internal attention and layer-mixing capacity, but the final emitted PhysTokens must be all zeros before training, within dtype tolerance. The preferred shape is a final trainable projection whose parameters are zero-initialized. It should not be a learnable gate in the injection path, and it should not require modifying the frozen Cosmos `crossattn_proj`.

The zero-start connector must preserve the current output contract:

- input: `decoder_states_all_layers` with shape `[28, T_gen, 3584]` or `[B, 28, T_gen, 3584]`
- output: `[B, 64, 100352]`
- injection: append output to `condition.crossattn_emb` before the network's existing projection

### Optimizer and Gradient Handling

The optimizer should receive only trainable parameters from the wrapper model. In PhysToken-only mode, this must produce a single effective trainable group for `phys_token_resampler.*`.

Gradient clipping must include the PhysToken branch. The current model-specific `clip_grad_norm_` path clips `self.net.parameters()`, which excludes a resampler attached to the wrapper. PhysToken-only mode must either clip all trainable wrapper parameters or explicitly include `phys_token_resampler.parameters()`.

### Checkpoint Loading and Saving

The Cosmos generator loads from the Post-Trained Starting Checkpoint. The PhysToken Resampler Branch is fresh initialized unless resuming from a PhysToken-only checkpoint.

Loading the base checkpoint must tolerate missing `phys_token_resampler.*` keys while still surfacing unrelated missing or unexpected keys. The implementation should avoid a broad non-strict load that hides real checkpoint mismatches.

Saved checkpoints must include `phys_token_resampler.*` so PhysToken-only training can resume and inference can use the trained branch.

### Inference Compatibility

Inference with a PhysToken-only checkpoint should use the existing PhysToken inference path:

- load the trained resampler from checkpoint
- load `decoder_states_all_layers` from the PhysToken cache
- append resampled PhysTokens before `crossattn_proj`
- keep Cosmos LoRA disabled because the experiment never creates LoRA adapters

The inference path should not require a different cache format.

## Data Flow

1. The GR1 dataset returns video frames, cached Reason1 text embeddings, and `phys_decoder_states_all_layers`.
2. `Text2WorldModelRectifiedFlow` builds the frozen Cosmos DiT from the Post-Trained Starting Checkpoint.
3. `PhysTokenResampler` maps all-layer Phys Decoder States to `[B, 64, 100352]`.
4. `inject_phys_tokens` appends those tokens to the raw Reason1 cross-attention context.
5. The frozen Cosmos network projects the combined raw context through its existing `crossattn_proj`.
6. Loss backpropagates through the frozen network into the appended PhysToken context and updates only `phys_token_resampler.*`.

## Error Handling and Guardrails

- If `train_only_phys_token=True` and `use_phys_token=False`, raise a configuration error during model setup.
- If `train_only_phys_token=True` and `use_lora=True` or `use_dora=True`, raise a configuration error during model setup.
- If any trainable parameter outside `phys_token_resampler.*` exists before optimizer construction, raise an error with the offending parameter names.
- If the dataloader omits `phys_decoder_states_all_layers`, keep the existing runtime error from PhysToken computation.
- If base checkpoint loading misses non-PhysToken keys, fail loudly rather than silently continuing.
- If gradient clipping excludes the PhysToken branch, tests should fail.

## Testing Strategy

### Configuration Tests

- Assert the new experiment resolves with `job.group = "phystoken_only"` and `job.name = "2b_groot_gr1_480_phystoken_only"`.
- Assert `use_lora is False`, `use_dora is False`, `use_phys_token is True`, and `train_only_phys_token is True`.
- Assert the dataloader keeps `phys_cache_dir = "phys_cache"` and `text_embeddings_cache_dir = "reason1_embeddings"`.

### Freeze Boundary Tests

- Build a small model or model double with `train_only_phys_token=True`.
- Assert all trainable parameter names start with `phys_token_resampler.`.
- Assert invalid combinations raise errors: PhysToken-only without PhysToken enabled, and PhysToken-only with LoRA or DoRA enabled.

### Resampler Initialization Tests

- Assert zero-start connector parameters are initialized to zero.
- Assert the resampler output shape remains `[B, 64, 100352]`.
- Assert initial output is all zeros within dtype tolerance before training.

### Injection Tests

- Preserve the existing raw-space injection tests that confirm PhysTokens are appended before projection.
- Add or update a test showing PhysToken-only still appends `[B, 64, 100352]` tokens and does not mutate the original condition object.

### Optimizer and Gradient Tests

- Assert optimizer construction in PhysToken-only mode includes only PhysToken branch parameters.
- Assert gradient clipping includes the PhysToken branch when the branch has gradients.

### Checkpoint Tests

- Assert loading the Post-Trained Starting Checkpoint path permits missing `phys_token_resampler.*` keys but does not permit unrelated missing keys.
- Assert model state dicts include `phys_token_resampler.*` for PhysToken-only checkpoints.

## Documentation Updates

- Update the GR1 LoRA post-training guide to distinguish the old joint PhysToken/Cosmos LoRA experiment from the new PhysToken-only experiment.
- Add the new training command for `predict2_phystoken_only_training_2b_groot_gr1_480`.
- Keep `CONTEXT.md` as glossary-only and avoid adding implementation details there.

## Acceptance Criteria

- The new experiment can be resolved by Hydra without enabling LoRA.
- A pre-optimizer assertion proves only `phys_token_resampler.*` is trainable.
- The optimizer has no Cosmos DiT or LoRA parameters in PhysToken-only mode.
- Raw-space injection behavior remains unchanged.
- Zero-start connector initialization is covered by tests.
- Base checkpoint loading does not hide unrelated checkpoint mismatches.
- Checkpoints include the trained PhysToken branch.
- Documentation points users to the PhysToken-only experiment as the recommended strategy after joint LoRA instability.

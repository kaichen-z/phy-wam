# Online GR1 Conditioning Migration Plan

**Goal:** Migrate the canonical GR1 training and inference paths away from offline Reason1 and PhysToken caches. The canonical path must compute Reason1 text conditioning online from captions and compute PhysToken conditioning online inside the model process from the raw first frame of the sampled input window.

**Architecture:** Keep Cosmos Reason1 semantics unchanged, preserve legacy PhysToken semantics unchanged, and change only the execution boundary and time alignment. Introduce an explicit `phys_token_encoder_config`, attach a frozen in-process online PhysToken encoder to the wrapper model like `text_encoder`, make the PhysToken core online-only, surface `phys_input_image` from the dataset, and switch the canonical GR1 experiments and `video2world` inference path to the new online pipeline.

**Tech Stack:** Python, PyTorch, attrs configs, Hydra config store, pytest, Docker container `cosmos`, vendored PhysX-Omni assets under `third_party/PhysX-Omni/`.

---

## Hard Constraints

- The canonical GR1 Reason1 path is **online caption encoding**, not frame-derived conditioning.
- The canonical GR1 PhysToken path is **in-process online encoding** from the **raw first frame of the sampled training or inference window** before Cosmos video resizing.
- PhysToken semantics must match the old cache script: same PhysX-Omni/Qwen-VL model family, same `basic_info` prompt template, same deterministic generation flow, same generated-span all-layer decoder states.
- The PhysToken core is **online-only** when `use_phys_token=True`. Do not keep a silent fallback to `phys_decoder_states_all_layers`.
- Canonical GR1 experiment names stay unchanged. Do not introduce `*_online_*` variants as the new default path.
- The GR1 PhysToken path remains `batch_size=1` during phase A. Do not add a new raw-image batching or padding contract in the same migration.
- `video2world` inference with PhysToken enabled only supports inputs with recoverable raw visual provenance:
  - image path: use the original image
  - video path: use the raw first frame of the actual conditional clip
- All Python commands run inside the existing Docker container `cosmos`.
- Smoke tests use `CUDA_VISIBLE_DEVICES=0`.

## Main Risks

- **Memory / throughput risk:** each rank now holds a frozen PhysX-Omni/Qwen-VL encoder in addition to the Cosmos model. This is the main implementation risk but not a design blocker.
- **Inference boundary risk:** `video2world` currently accepts cache-driven PhysToken inputs; moving it online.
- **Blast-radius risk:** several tests, docs, and scripts currently encode cache semantics into their assertions and examples.

## Container Command Template

Assume the repo is mounted inside the `cosmos` container at `/workspace`.

```bash
docker exec cosmos bash -lc '
set -euo pipefail
cd /workspace
export HF_HOME=/workspace/.cache/huggingface
export HF_ENDPOINT=${HF_ENDPOINT:-https://hf-mirror.com}
export HF_HUB_DISABLE_XET=1
export IMAGINAIRE_OUTPUT_ROOT=/workspace/outputs/imaginaire
'
```

For GPU smoke tests, add `CUDA_VISIBLE_DEVICES=0` inside the container command.

## File Structure

- Create: `cosmos_predict2/_src/predict2/text_encoders/phys_token_encoder.py`
- Create: `cosmos_predict2/_src/predict2/text_encoders/phys_token_encoder_test.py`
- Modify: `cosmos_predict2/_src/predict2/datasets/local_datasets/dataset_video.py`
- Modify: `cosmos_predict2/_src/predict2/models/text2world_model_rectified_flow.py`
- Modify: `cosmos_predict2/_src/predict2/models/text2world_model_rectified_flow_phys_token_test.py`
- Modify: `cosmos_predict2/_src/predict2/inference/video2world.py`
- Modify: `cosmos_predict2/experiments/base/groot_lora.py`
- Modify: `cosmos_predict2/experiments/base/groot_lora_test.py`
- Modify or replace: `cosmos_predict2/_src/predict2/datasets/local_datasets/dataset_video_phys_cache_test.py`
- Modify: `docs/post-training_video2world_gr00t_lora.md`
- Modify: `docs/phystoken_inference_guide.md`
- Consider adding ADR: `docs/adr/0002-online-gr1-conditioning-for-phystoken.md`

---

## Phase A: Canonical Path Migration

### Task 1: Add an Explicit Online PhysToken Encoder

**Files:**
- Create: `cosmos_predict2/_src/predict2/text_encoders/phys_token_encoder.py`
- Create: `cosmos_predict2/_src/predict2/text_encoders/phys_token_encoder_test.py`

- [x] Add a `PhysTokenEncoderConfig` that mirrors `TextEncoderConfig` in lifecycle shape but not semantics.
- [x] Set default resources to:
  - `modelpath="third_party/PhysX-Omni/pretrain"`
  - `prompt_path="third_party/PhysX-Omni/dataset/example_64_finetune_rle.txt"`
- [x] Port the generated-span extraction logic from `scripts/cache_phys_tokens.py` into a reusable class method, not a one-off script helper.
- [x] Keep the encoder frozen and wrapper-owned; do not make it trainable, FSDP-managed, or checkpoint-managed.
- [x] Add focused unit tests that mock the heavy model/processor and cover:
  - prompt template loading
  - deterministic generation call shape
  - all-layer generated-span extraction contract

**Validation:**

```bash
docker exec cosmos bash -lc '
set -euo pipefail
cd /workspace
export HF_HOME=/workspace/.cache/huggingface
python -m pytest cosmos_predict2/_src/predict2/text_encoders/phys_token_encoder_test.py -q
'
```

### Task 2: Surface Window-Aligned Raw PhysToken Input from `VideoDataset`

**Files:**
- Modify: `cosmos_predict2/_src/predict2/datasets/local_datasets/dataset_video.py`
- Modify or replace: `cosmos_predict2/_src/predict2/datasets/local_datasets/dataset_video_phys_cache_test.py`

- [x] Refactor video sampling so the dataset keeps both:
  - the sampled raw frame sequence needed to derive `phys_input_image`
  - the resized training tensor used by Cosmos
- [x] Define `phys_input_image` as the raw first frame of the sampled window, carried as an unbatched image tensor suitable for default collate at `batch_size=1`.
- [x] Preserve current caption loading semantics.
- [x] Remove cache assumptions from the canonical GR1 dataset path. If cache-related constructor args stay temporarily in `VideoDataset`, they must not be used by the canonical GR1 experiments.
- [x] Replace cache-centric tests with online-input tests covering:
  - `phys_input_image` exists and matches the sampled window's first frame
  - no cache tensor fields are emitted in the canonical online path
  - `batch_size=1` remains the expected GR1 PhysToken contract

**Validation:**

```bash
docker exec cosmos bash -lc '
set -euo pipefail
cd /workspace
export HF_HOME=/workspace/.cache/huggingface
python -m pytest cosmos_predict2/_src/predict2/datasets/local_datasets/dataset_video_phys_cache_test.py -q
'
```

### Task 3: Make the PhysToken Core Online-Only

**Files:**
- Modify: `cosmos_predict2/_src/predict2/models/text2world_model_rectified_flow.py`
- Modify: `cosmos_predict2/_src/predict2/models/text2world_model_rectified_flow_phys_token_test.py`

- [x] Add `phys_token_encoder_config` to `Text2WorldModelRectifiedFlowConfig`.
- [x] Instantiate `self.phys_token_encoder` alongside `self.text_encoder` when configured.
- [x] Replace `_compute_phys_tokens` input expectations:
  - require `phys_input_image`
  - require `phys_token_encoder_config`
  - compute online decoder states inside the wrapper
  - feed the result into `phys_token_resampler`
- [x] Remove legacy acceptance of `phys_decoder_states_all_layers` in the core model path.
- [x] Keep the PhysToken resampler trainable boundary untouched: only `phys_token_resampler.*` stays trainable in `train_only_phys_token=True`.
- [x] Update model tests to mock the new online encoder rather than constructing fake cache tensors.
- [x] Ensure failure messages are explicit and actionable.

**Validation:**

```bash
docker exec cosmos bash -lc '
set -euo pipefail
cd /workspace
export HF_HOME=/workspace/.cache/huggingface
python -m pytest \
  cosmos_predict2/_src/predict2/models/text2world_model_rectified_flow_phys_token_test.py \
  cosmos_predict2/_src/predict2/models/text2world_model_rectified_flow_train_boundary_test.py \
  -q
'
```

### Task 4: Switch Canonical GR1 Experiments to Online Reason1 + Online PhysToken

**Files:**
- Modify: `cosmos_predict2/experiments/base/groot_lora.py`
- Modify: `cosmos_predict2/experiments/base/groot_lora_test.py`

- [x] Remove `text_embeddings_cache_dir="reason1_embeddings"` from the canonical GR1 experiments.
- [x] Remove `phys_cache_dir="phys_cache"` from the canonical GR1 PhysToken experiments.
- [x] Restore official-style online Reason1 by setting `text_encoder_config.compute_online=True` on the canonical GR1 training routes.
- [x] Add `phys_token_encoder_config` to the canonical PhysToken routes.
- [x] Keep canonical experiment names unchanged:
  - `predict2_lora_training_2b_groot_gr1_480_phys_token`
  - `predict2_phystoken_only_training_2b_groot_gr1_480`
- [x] For `predict2_lora_training_2b_groot_gr1_480_phys_token_cached_reason1`, do not preserve cache semantics. Either repoint it to the online config with an explicit deprecation comment or remove it if tests/docs no longer require it.
- [x] Update config tests so they assert online Reason1 / online PhysToken config instead of cache paths.

**Validation:**

```bash
docker exec cosmos bash -lc '
set -euo pipefail
cd /workspace
export HF_HOME=/workspace/.cache/huggingface
python -m pytest cosmos_predict2/experiments/base/groot_lora_test.py -q
'
```

### Task 5: Migrate `video2world` PhysToken Inference to Online Inputs

**Files:**
- Modify: `cosmos_predict2/_src/predict2/inference/video2world.py`
- Add tests if needed near the inference module

- [x] Remove the `phys_cache_path` entry point from the canonical inference path.
- [x] Reuse the online PhysToken encoder owned by the model wrapper.
- [x] For image-path inference with PhysToken enabled, use the original input image as `phys_input_image`.
- [x] For video-path inference with PhysToken enabled, derive `phys_input_image` from the raw first frame of the actual conditional clip used by inference, not whole-video frame 0.
- [x] Preserve existing online Reason1 behavior.
- [x] Add focused tests around `_get_data_batch_input` / inference data preparation so unsupported inputs error before sampling.

**Validation:**

```bash
docker exec cosmos bash -lc '
set -euo pipefail
cd /workspace
export HF_HOME=/workspace/.cache/huggingface
python -m pytest cosmos_predict2/_src/predict2/inference -k phys_token -q
'
```

### Task 6: Update Documentation and Capture the Decision

**Files:**
- Modify: `docs/post-training_video2world_gr00t_lora.md`
- Modify: `docs/phystoken_inference_guide.md`
- Consider add: `docs/adr/0002-online-gr1-conditioning-for-phystoken.md`

- [x] Rewrite GR1 training docs so the canonical path is online Reason1 + online PhysToken.
- [x] Remove instructions that require precomputing `reason1_embeddings` or `phys_cache` for the canonical path.
- [x] Rewrite the PhysToken inference guide around online visual evidence instead of cache files.
- [x] Add a concise ADR if the implementation confirms the planned architecture without material deviations.

---

## Phase A Verification

### Focused Unit-Test Pass

- [x] Run the focused pytest commands from Tasks 1-5 inside `cosmos`.

### GPU 0 Smoke Test: PhysToken-Only Training

- [x] Run a 1-GPU, 2-iteration smoke test on GPU 0:

```bash
docker exec cosmos bash -lc '
set -euo pipefail
cd /workspace
export HF_HOME=/workspace/.cache/huggingface
export HF_ENDPOINT=${HF_ENDPOINT:-https://hf-mirror.com}
export HF_HUB_DISABLE_XET=1
export IMAGINAIRE_OUTPUT_ROOT=/workspace/outputs/imaginaire_online_conditioning
CUDA_VISIBLE_DEVICES=0 torchrun --nproc_per_node=1 --master_port=12341 -m scripts.train \
  --config=cosmos_predict2/_src/predict2/configs/video2world/config.py -- \
  experiment=predict2_phystoken_only_training_2b_groot_gr1_480 \
  trainer.max_iter=2 \
  checkpoint.save_iter=1 \
  job.wandb_mode=disabled
'
```

- [x] Verify:
  - model init succeeds inside `cosmos`
  - online Reason1 path executes
  - online PhysToken path executes
  - no cache path is required
  - checkpoint save still works

### Optional GPU 0 Smoke Test: `video2world` Online PhysToken Prep

- [ ] If runtime permits, run a minimal image-path or video-path inference smoke on GPU 0 using `num_steps=1` to exercise the online PhysToken prep path. (Not run; covered at unit level by `video2world_phys_token_test.py`.)

---

## Phase B Backlog: Repository Cleanup

Phase B is **not** required to land the phase-A migration, but it must remain visible and scoped.

- [ ] Remove obsolete offline-cache scripts if they are no longer needed:
  - `scripts/cache_phys_tokens.py`
  - `scripts/cache_reason1_embeddings_for_gr1_dataset.py`
- [ ] Remove or rewrite cache-specific tests once all remaining callers are migrated.
- [ ] Remove cache-oriented doc sections and examples that are no longer canonical.
- [ ] Remove legacy cache-related config knobs from `VideoDataset` if no supported caller remains.
- [ ] Remove any remaining `phys_cache_path` or GR1 cache assumptions from inference helpers and scripts.

---

## Suggested Implementation Order

1. Task 1: online PhysToken encoder abstraction
2. Task 2: dataset raw-frame surfacing
3. Task 3: online-only PhysToken core
4. Task 4: canonical GR1 experiment migration
5. Task 5: inference migration
6. Task 6: docs + ADR
7. Smoke tests on GPU 0 inside `cosmos`

## Exit Criteria

- Canonical GR1 experiments no longer require `reason1_embeddings` or `phys_cache`.
- Canonical GR1 PhysToken training uses online Reason1 and online PhysToken with unchanged semantics.
- The PhysToken core no longer accepts offline cache tensors as a supported execution mode.
- `video2world` PhysToken inference is online for supported visual-input paths.
- Focused tests pass in `cosmos`, and the 2-iteration GPU 0 smoke test passes.

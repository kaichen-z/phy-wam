# GR1 LoRA Blog-Aligned Hydra Design

## Goal

Add a derived Cosmos Predict2.5 Hydra experiment that runs GR1 robot video LoRA post-training inside this repository while aligning the important training choices from the Hugging Face/NVIDIA robot video LoRA blog.

This design intentionally does not switch to Diffusers or Accelerate. The blog is treated as the public recipe source, and this repository's existing `scripts.train`, Hydra config registry, DCP checkpoints, and inference tooling remain the execution stack.

## Sources

- Hugging Face/NVIDIA blog: https://huggingface.co/blog/nvidia/cosmos-fine-tuning-for-robot-video-generation
- Existing GR1 Hydra recipe: `cosmos_predict2/experiments/base/groot.py`
- Existing repository LoRA recipe: `cosmos_predict2/experiments/base/cosmos_nemo_assets_lora.py`
- Existing GR1 prompt script: `scripts/create_prompts_for_gr1_dataset.py`
- Existing checkpoint conversion script: `scripts/convert_distcp_to_pt.py`

## Decisions

Use a separate experiment file:

- Add `cosmos_predict2/experiments/base/groot_lora.py`.
- Register `predict2_lora_training_2b_groot_gr1_480_blog_aligned`.
- Do not modify the existing full post-training GR1 recipe in `groot.py`.
- Do not place the GR1 recipe in the Nemo LoRA file.

Use the blog-aligned starting point:

- Start from the 2B post-trained base checkpoint, matching the blog's `diffusers/base/post-trained` revision.
- In this repository, that maps to `MODEL_CHECKPOINTS[ModelKey(post_trained=True)]`.

Use GR1 training data:

- Default dataset directory: `datasets/benchmark_train/gr1`.
- The directory must contain `videos/*.mp4`, `metas/*.txt`, and `metadata.csv`.
- Use `scripts.create_prompts_for_gr1_dataset` to generate `metas/*.txt`.
- The public download command should use the current Hugging Face repository identifier `nvidia/PhysicalAI-Robotics-GR00T-GR1`; the dataset is referred to as GR1-100 in the surrounding docs and blog.

Use blog-aligned video shape:

- `num_frames=93`
- `video_size=(432, 768)`
- per-GPU `batch_size=1`
- distributed sampler
- `num_workers=4`
- `drop_last=True`

Use blog-aligned LoRA defaults:

- `use_lora=True`
- `use_dora=False`
- `lora_rank=32`
- `lora_alpha=32`
- `init_lora_weights=True`
- repository module targets: `q_proj,k_proj,v_proj,output_proj,mlp.layer1,mlp.layer2`

The blog's Diffusers module target names are not used directly because this repository has different module names. The selected target list is the existing repository LoRA target list for Cosmos Predict2.5.

Keep DoRA available as an override:

```bash
model.config.use_dora=True
```

Use fixed two-frame conditioning:

- `min_num_conditional_frames=2`
- `max_num_conditional_frames=2`
- `conditional_frames_probs=None`
- `conditioning_strategy="frame_replace"`
- `denoise_replace_gt_frames=True`

This matches the blog's training loss description where the first two frames are conditioning context and loss is applied to non-conditioned frames.

Use repository optimizer and scheduler wiring:

- Optimizer group: existing `fusedadamw`.
- LR: keep the repository LoRA value `2 ** (-14.5)` unless implementation-time inspection of the exact blog script exposes a concrete different CLI default.
- `weight_decay=0.001`, matching the existing repository LoRA recipe.
- Scheduler group: existing `lambdalinear`.
- `warm_up_steps=[2_000]`, `f_max=[0.5]`, `f_min=[0.2]`, `cycle_lengths=[11500]`.

The blog describes AdamW with linear warmup and linear decay, but its published command does not pass a learning rate. This design preserves the repository's known LoRA LR and scheduler shape while setting the total cycle length to the blog-equivalent step budget.

Use blog-equivalent step count for 4 GPUs:

- GR1 train set: approximately 92 videos.
- 4 GPUs with per-GPU batch size 1 gives about 23 optimizer steps per epoch.
- Blog 500 epochs maps to `trainer.max_iter=11500`.
- Blog checkpoint every 100 epochs maps to `checkpoint.save_iter=2300`.

## Commands

Docker setup:

```bash
docker run -d --name cosmos-gr1-lora --gpus all --ipc=host \
  --ulimit memlock=-1 --ulimit stack=67108864 --network=host \
  -e HTTP_PROXY=http://127.0.0.1:52140 \
  -e HTTPS_PROXY=http://127.0.0.1:52140 \
  -e NO_PROXY=localhost,127.0.0.1,::1 \
  -v /nvme3/zeyang/projects/cosmos-predict2.5:/workspace \
  -w /workspace \
  nvcr.io/nvidia/pytorch:25.09-py3 sleep infinity
```

Install repository dependencies inside the persistent container, following `DEV_NOTES.md`:

```bash
docker exec cosmos-gr1-lora bash -lc '
pip install --no-deps -e packages/cosmos-cuda -e packages/cosmos-oss -e packages/cosmos-gradio -e .
UV_HTTP_TIMEOUT=1800 uv pip install --system --break-system-packages \
  -e packages/cosmos-cuda -e packages/cosmos-oss -e packages/cosmos-gradio -e .
UV_HTTP_TIMEOUT=1800 uv pip install --system --break-system-packages decord==0.6.0
UV_HTTP_TIMEOUT=1800 uv pip install --system --break-system-packages megatron-core==0.14.0
apt-get update
DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends ffmpeg
'
```

Run experiment commands through `docker exec` with Hugging Face cache and mirror environment:

```bash
docker exec -e HF_TOKEN="$HF_TOKEN" \
  -e HF_HOME=/workspace/.cache/huggingface \
  -e HF_ENDPOINT=https://hf-mirror.com \
  -e HF_HUB_DISABLE_XET=1 \
  -e IMAGINAIRE_OUTPUT_ROOT=/workspace/outputs/imaginaire \
  cosmos-gr1-lora bash -lc '<command>'
```

The smoke test should set `CUDA_VISIBLE_DEVICES=4` inside `<command>`. The 4-GPU run should set `CUDA_VISIBLE_DEVICES=4,5,6,7`.

Legacy one-shot `docker run -it` usage is intentionally not the primary route for this experiment because the local smoke notes use a persistent NGC container to avoid the host glibc mismatch.

Optional image-based route for future cleanup:

```bash
image_tag=$(docker build -f Dockerfile -q .)
docker run -it --runtime=nvidia --ipc=host --rm \
  --gpus '"device=4,5,6,7"' \
  -v /nvme3/zeyang/projects/cosmos-predict2.5:/workspace \
  -w /workspace \
  -e HF_TOKEN="$HF_TOKEN" \
  -e HF_HOME=/workspace/.cache/huggingface \
  -e HF_ENDPOINT=https://hf-mirror.com \
  -e HF_HUB_DISABLE_XET=1 \
  -e IMAGINAIRE_OUTPUT_ROOT=/workspace/outputs/imaginaire \
  "$image_tag"
```

For the single-GPU smoke test with the optional image route, launch the same image with `--gpus '"device=4"'`.

Data preparation:

```bash
hf download nvidia/PhysicalAI-Robotics-GR00T-GR1 \
  --repo-type dataset \
  --local-dir datasets/benchmark_train/hf_gr1 \
  --include "*.mp4*" "metadata.csv"

mkdir -p datasets/benchmark_train/gr1/videos
mv datasets/benchmark_train/hf_gr1/gr1/*.mp4 datasets/benchmark_train/gr1/videos/
mv datasets/benchmark_train/hf_gr1/metadata.csv datasets/benchmark_train/gr1/

python -m scripts.create_prompts_for_gr1_dataset \
  --dataset_path datasets/benchmark_train/gr1 \
  --meta_csv datasets/benchmark_train/gr1/metadata.csv
```

Single-GPU smoke test on GPU 4:

```bash
CUDA_VISIBLE_DEVICES=4 torchrun --nproc_per_node=1 --master_port=12341 -m scripts.train \
  --config=cosmos_predict2/_src/predict2/configs/video2world/config.py -- \
  experiment=predict2_lora_training_2b_groot_gr1_480_blog_aligned \
  trainer.max_iter=2 \
  checkpoint.save_iter=1 \
  job.wandb_mode=disabled
```

Four-GPU training on GPUs 4,5,6,7:

```bash
CUDA_VISIBLE_DEVICES=4,5,6,7 torchrun --nproc_per_node=4 --master_port=12341 -m scripts.train \
  --config=cosmos_predict2/_src/predict2/configs/video2world/config.py -- \
  experiment=predict2_lora_training_2b_groot_gr1_480_blog_aligned \
  job.wandb_mode=disabled
```

Checkpoint conversion:

```bash
CHECKPOINTS_DIR=${IMAGINAIRE_OUTPUT_ROOT:-/tmp/imaginaire4-output}/cosmos_predict_v2p5/lora/2b_groot_gr1_480_blog_aligned/checkpoints
CHECKPOINT_ITER=$(cat "$CHECKPOINTS_DIR/latest_checkpoint.txt")
CHECKPOINT_DIR="$CHECKPOINTS_DIR/$CHECKPOINT_ITER"

python scripts/convert_distcp_to_pt.py "$CHECKPOINT_DIR/model" "$CHECKPOINT_DIR"
```

Inference:

```bash
CUDA_VISIBLE_DEVICES=4,5,6,7 torchrun --nproc_per_node=4 examples/inference.py \
  -i assets/sample_gr00t_dreams_gr1/gr00t_image2world.json \
  -o outputs/gr00t_gr1_lora_blog_aligned \
  --checkpoint-path "$CHECKPOINT_DIR/model_ema_bf16.pt" \
  --experiment predict2_lora_training_2b_groot_gr1_480_blog_aligned
```

## Error Handling

The implementation should fail early when:

- `datasets/benchmark_train/gr1/videos` is missing or empty.
- `datasets/benchmark_train/gr1/metas` is missing or empty.
- The checkpoint cannot be resolved from the registered post-trained model key.
- PEFT is unavailable when LoRA is enabled.

Operational guidance:

- Run the single-GPU smoke test before the 4-GPU run.
- Set `HF_HOME` and `IMAGINAIRE_OUTPUT_ROOT` to paths with enough space.
- Use `job.wandb_mode=disabled` unless W&B credentials are intentionally configured.

## Verification

Implementation verification should include:

- Hydra config composition for `predict2_lora_training_2b_groot_gr1_480_blog_aligned`.
- A dataset/prompt directory check after preprocessing.
- A one-GPU smoke run with `trainer.max_iter=2` and `checkpoint.save_iter=1`.
- Confirmation that LoRA parameters are injected and trainable while base weights stay frozen.
- Confirmation that a DCP checkpoint is saved.
- Conversion of the smoke checkpoint with `scripts/convert_distcp_to_pt.py`.

## Out of Scope

- Creating a separate `~/projects/cosmos-diffuser` repository.
- Using Diffusers or Accelerate as the training entrypoint.
- Saving or loading Diffusers `pytorch_lora_weights.safetensors` adapters.
- Reproducing the blog's evaluation scripts and metrics in this change.
- Running the full 4-GPU training before the single-GPU chain is confirmed.

# GR1 LoRA Blog-Aligned Hydra Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a Docker-first, blog-aligned GR1 LoRA Hydra recipe for Cosmos Predict2.5-2B inside this repository.

**Architecture:** Add a focused `groot_lora.py` experiment module that combines the existing GR1 `VideoDataset` path with the repository LoRA model settings. Keep training on the existing `scripts.train` + Hydra + DCP stack, and document execution through the persistent NGC Docker container pattern from `DEV_NOTES.md`.

**Tech Stack:** Python, Hydra ConfigStore, Cosmos Predict2.5 LazyConfig, PEFT LoRA/DoRA, PyTorch distributed `torchrun`, Docker/NGC `nvcr.io/nvidia/pytorch:25.09-py3`.

---

## File Structure

- Create: `cosmos_predict2/experiments/base/groot_lora.py`
  - Owns the new derived Hydra experiment and its GR1 dataloader.
- Create: `cosmos_predict2/experiments/base/groot_lora_test.py`
  - Verifies the experiment composes and exposes the exact agreed config values.
- Create: `docs/post-training_video2world_gr00t_lora.md`
  - Documents Docker setup, data prep, smoke, 4-GPU training, checkpoint conversion, inference, and DoRA override.
- Modify: `docs/post-training.md`
  - Adds a link to the new GR1 LoRA guide.
- Modify: `README.md`
  - Adds a link to the new GR1 LoRA guide under Post-Training.

Do not modify existing unrelated dirty files. At the time this plan was written, unrelated local changes included `docs/inference_robot_action_cond.md`, `=0.6.0`, and two `docker/ngc25.09...Dockerfile` files.

## Docker Execution Convention

All commands that exercise the repository should run inside the persistent Docker container pattern from `DEV_NOTES.md`:

```bash
docker exec -e HF_TOKEN="$HF_TOKEN" \
  -e HF_HOME=/workspace/.cache/huggingface \
  -e HF_ENDPOINT=https://hf-mirror.com \
  -e HF_HUB_DISABLE_XET=1 \
  -e IMAGINAIRE_OUTPUT_ROOT=/workspace/outputs/imaginaire \
  cosmos-gr1-lora bash -lc '<command>'
```

Use `CUDA_VISIBLE_DEVICES=4` inside `<command>` for single-GPU smoke. Use `CUDA_VISIBLE_DEVICES=4,5,6,7` inside `<command>` for 4-GPU training and inference.

### Task 1: Write the Failing Config Test

**Files:**
- Create: `cosmos_predict2/experiments/base/groot_lora_test.py`

- [ ] **Step 1: Create the test file**

```python
# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from cosmos_predict2._src.imaginaire.utils.config_helper import override
from cosmos_predict2._src.predict2.configs.video2world.config import make_config
from cosmos_predict2.config import MODEL_CHECKPOINTS, ModelKey


def test_predict2_lora_training_2b_groot_gr1_480_blog_aligned_config():
    config = make_config()
    config = override(config, ["--", "experiment=predict2_lora_training_2b_groot_gr1_480_blog_aligned"])

    assert config.job.project == "cosmos_predict_v2p5"
    assert config.job.group == "lora"
    assert config.job.name == "2b_groot_gr1_480_blog_aligned"

    assert config.dataloader_train.dataset.dataset_dir == "datasets/benchmark_train/gr1"
    assert config.dataloader_train.dataset.num_frames == 93
    assert tuple(config.dataloader_train.dataset.video_size) == (432, 768)
    assert config.dataloader_train.batch_size == 1

    assert config.checkpoint.load_path == MODEL_CHECKPOINTS[ModelKey(post_trained=True)].s3.uri
    assert config.checkpoint.save_iter == 2300

    assert config.optimizer.lr == 2 ** (-14.5)
    assert config.optimizer.weight_decay == 0.001
    assert config.scheduler.warm_up_steps == [2_000]
    assert config.scheduler.f_max == [0.5]
    assert config.scheduler.f_min == [0.2]
    assert config.scheduler.cycle_lengths == [11_500]

    assert config.trainer.max_iter == 11_500
    assert config.trainer.run_validation is False

    model_config = config.model.config
    assert model_config.use_lora is True
    assert model_config.use_dora is False
    assert model_config.lora_rank == 32
    assert model_config.lora_alpha == 32
    assert model_config.lora_target_modules == "q_proj,k_proj,v_proj,output_proj,mlp.layer1,mlp.layer2"
    assert model_config.min_num_conditional_frames == 2
    assert model_config.max_num_conditional_frames == 2
    assert model_config.conditional_frames_probs is None
    assert model_config.conditioning_strategy == "frame_replace"
    assert model_config.denoise_replace_gt_frames is True
```

- [ ] **Step 2: Run the test and verify it fails**

Run:

```bash
docker exec -e HF_HOME=/workspace/.cache/huggingface \
  -e HF_ENDPOINT=https://hf-mirror.com \
  -e HF_HUB_DISABLE_XET=1 \
  cosmos-gr1-lora bash -lc \
  'pytest cosmos_predict2/experiments/base/groot_lora_test.py -q'
```

Expected: FAIL with an error that `predict2_lora_training_2b_groot_gr1_480_blog_aligned` cannot be found.

- [ ] **Step 3: Commit the failing test**

```bash
git add cosmos_predict2/experiments/base/groot_lora_test.py
git commit -m "test: cover GR1 LoRA blog-aligned config"
```

### Task 2: Add the Blog-Aligned Hydra Experiment

**Files:**
- Create: `cosmos_predict2/experiments/base/groot_lora.py`
- Test: `cosmos_predict2/experiments/base/groot_lora_test.py`

- [ ] **Step 1: Create `groot_lora.py`**

```python
# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from hydra.core.config_store import ConfigStore

from cosmos_predict2._src.imaginaire.lazy_config import LazyCall as L
from cosmos_predict2._src.predict2.datasets.local_datasets.dataset_video import (
    VideoDataset,
    get_generic_dataloader,
    get_sampler,
)
from cosmos_predict2.config import MODEL_CHECKPOINTS, ModelKey


DEFAULT_CHECKPOINT = MODEL_CHECKPOINTS[ModelKey(post_trained=True)]


example_video_dataset_gr1_lora = L(VideoDataset)(
    dataset_dir="datasets/benchmark_train/gr1",
    num_frames=93,
    video_size=(432, 768),
)

dataloader_train_gr1_lora = L(get_generic_dataloader)(
    dataset=example_video_dataset_gr1_lora,
    sampler=L(get_sampler)(dataset=example_video_dataset_gr1_lora),
    batch_size=1,
    drop_last=True,
    num_workers=4,
    pin_memory=True,
)

_lora_defaults = [
    f"/experiment/{DEFAULT_CHECKPOINT.experiment}",
    {"override /data_train": "mock"},
    {"override /data_val": "mock"},
    "_self_",
]

_lora_checkpoint = dict(
    save_iter=2300,
    load_path=DEFAULT_CHECKPOINT.s3.uri,
    load_from_object_store=dict(
        enabled=False,
    ),
    save_to_object_store=dict(
        enabled=False,
    ),
)

_lora_optimizer = dict(
    lr=2 ** (-14.5),
    weight_decay=0.001,
)

_lora_scheduler = dict(
    f_max=[0.5],
    f_min=[0.2],
    warm_up_steps=[2_000],
    cycle_lengths=[11_500],
)

_lora_trainer = dict(
    run_validation=False,
    logging_iter=100,
    max_iter=11_500,
    callbacks=dict(
        heart_beat=dict(
            save_s3=False,
        ),
        iter_speed=dict(
            hit_thres=200,
            save_s3=False,
        ),
        device_monitor=dict(
            save_s3=False,
        ),
        every_n_sample_reg=dict(
            every_n=2300,
            save_s3=False,
        ),
        every_n_sample_ema=dict(
            every_n=2300,
            save_s3=False,
        ),
        wandb=dict(
            save_s3=False,
        ),
        wandb_10x=dict(
            save_s3=False,
        ),
        dataloader_speed=dict(
            save_s3=False,
        ),
    ),
)

_lora_model = dict(
    config=dict(
        use_lora=True,
        use_dora=False,
        lora_rank=32,
        lora_alpha=32,
        lora_target_modules="q_proj,k_proj,v_proj,output_proj,mlp.layer1,mlp.layer2",
        init_lora_weights=True,
        min_num_conditional_frames=2,
        max_num_conditional_frames=2,
        conditional_frames_probs=None,
        conditioning_strategy="frame_replace",
        denoise_replace_gt_frames=True,
    ),
)

_lora_model_parallel = dict(
    context_parallel_size=1,
)


# Blog-aligned GR1 LoRA configuration.
# Single-GPU smoke:
# CUDA_VISIBLE_DEVICES=4 torchrun --nproc_per_node=1 --master_port=12341 -m scripts.train --config=cosmos_predict2/_src/predict2/configs/video2world/config.py -- experiment=predict2_lora_training_2b_groot_gr1_480_blog_aligned trainer.max_iter=2 checkpoint.save_iter=1 job.wandb_mode=disabled
# Four-GPU training:
# CUDA_VISIBLE_DEVICES=4,5,6,7 torchrun --nproc_per_node=4 --master_port=12341 -m scripts.train --config=cosmos_predict2/_src/predict2/configs/video2world/config.py -- experiment=predict2_lora_training_2b_groot_gr1_480_blog_aligned job.wandb_mode=disabled
predict2_lora_training_2b_groot_gr1_480_blog_aligned = dict(
    defaults=_lora_defaults,
    job=dict(
        project="cosmos_predict_v2p5",
        group="lora",
        name="2b_groot_gr1_480_blog_aligned",
    ),
    dataloader_train=dataloader_train_gr1_lora,
    dataloader_val=None,
    checkpoint=_lora_checkpoint,
    optimizer=_lora_optimizer,
    scheduler=_lora_scheduler,
    trainer=_lora_trainer,
    model=_lora_model,
    model_parallel=_lora_model_parallel,
)

cs = ConfigStore.instance()

for _item in [
    predict2_lora_training_2b_groot_gr1_480_blog_aligned,
]:
    experiment_name = [name.lower() for name, value in globals().items() if value is _item][0]
    cs.store(
        group="experiment",
        package="_global_",
        name=experiment_name,
        node=_item,
    )
```

- [ ] **Step 2: Run the config test**

Run:

```bash
docker exec -e HF_HOME=/workspace/.cache/huggingface \
  -e HF_ENDPOINT=https://hf-mirror.com \
  -e HF_HUB_DISABLE_XET=1 \
  cosmos-gr1-lora bash -lc \
  'pytest cosmos_predict2/experiments/base/groot_lora_test.py -q'
```

Expected: PASS.

- [ ] **Step 3: Run a direct config composition smoke**

Run:

```bash
docker exec -e HF_HOME=/workspace/.cache/huggingface \
  -e HF_ENDPOINT=https://hf-mirror.com \
  -e HF_HUB_DISABLE_XET=1 \
  cosmos-gr1-lora bash -lc \
  'python - <<'"'"'PY'"'"'
from cosmos_predict2._src.imaginaire.utils.config_helper import override
from cosmos_predict2._src.predict2.configs.video2world.config import make_config

config = make_config()
config = override(config, ["--", "experiment=predict2_lora_training_2b_groot_gr1_480_blog_aligned"])
print(config.job.path)
print(config.checkpoint.save_iter)
print(config.model.config.use_lora, config.model.config.use_dora)
print(config.model.config.min_num_conditional_frames, config.model.config.max_num_conditional_frames)
PY'
```

Expected output includes:

```text
cosmos_predict_v2p5/lora/2b_groot_gr1_480_blog_aligned
2300
True False
2 2
```

- [ ] **Step 4: Commit the experiment**

```bash
git add cosmos_predict2/experiments/base/groot_lora.py cosmos_predict2/experiments/base/groot_lora_test.py
git commit -m "feat: add GR1 LoRA blog-aligned experiment"
```

### Task 3: Add the Docker-First User Guide

**Files:**
- Create: `docs/post-training_video2world_gr00t_lora.md`

- [ ] **Step 1: Create the guide**

````markdown
# Video2World LoRA Post-training for GR1 Robot Video

This guide runs a repository-native Hydra LoRA recipe for GR1 robot video generation while aligning the main training choices from the Hugging Face/NVIDIA Cosmos Predict2.5 LoRA/DoRA robot video blog.

The training entrypoint is still `scripts.train`; this guide does not use Diffusers or Accelerate for training.

## Docker Environment

Use the persistent NGC container route from `DEV_NOTES.md`:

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

Install dependencies in the container:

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

Run all subsequent commands through:

```bash
docker exec -e HF_TOKEN="$HF_TOKEN" \
  -e HF_HOME=/workspace/.cache/huggingface \
  -e HF_ENDPOINT=https://hf-mirror.com \
  -e HF_HUB_DISABLE_XET=1 \
  -e IMAGINAIRE_OUTPUT_ROOT=/workspace/outputs/imaginaire \
  cosmos-gr1-lora bash -lc '<command>'
```

## Data

```bash
docker exec -e HF_TOKEN="$HF_TOKEN" \
  -e HF_HOME=/workspace/.cache/huggingface \
  -e HF_ENDPOINT=https://hf-mirror.com \
  -e HF_HUB_DISABLE_XET=1 \
  cosmos-gr1-lora bash -lc '
hf download nvidia/PhysicalAI-Robotics-GR00T-GR1 \
  --repo-type dataset \
  --local-dir datasets/benchmark_train/hf_gr1 \
  --include "*.mp4*" "metadata.csv"

mkdir -p datasets/benchmark_train/gr1/videos
mv datasets/benchmark_train/hf_gr1/gr1/*.mp4 datasets/benchmark_train/gr1/videos/ || true
mv datasets/benchmark_train/hf_gr1/metadata.csv datasets/benchmark_train/gr1/ || true

python -m scripts.create_prompts_for_gr1_dataset \
  --dataset_path datasets/benchmark_train/gr1 \
  --meta_csv datasets/benchmark_train/gr1/metadata.csv
'
```

Expected dataset layout:

```text
datasets/benchmark_train/gr1/
├── metadata.csv
├── metas/
│   └── *.txt
└── videos/
    └── *.mp4
```

## Configuration

Hydra experiment:

```text
predict2_lora_training_2b_groot_gr1_480_blog_aligned
```

Important defaults:

- Start checkpoint: Cosmos Predict2.5-2B post-trained base.
- Resolution and frames: 432x768, 93 frames.
- Conditioning: fixed first two frames.
- LoRA: rank 32, alpha 32.
- DoRA: off by default; enable with `model.config.use_dora=True`.
- 4-GPU run length: `trainer.max_iter=11500`.
- Checkpoint interval: `checkpoint.save_iter=2300`.

## Single-GPU Smoke Test

```bash
docker exec -e HF_TOKEN="$HF_TOKEN" \
  -e HF_HOME=/workspace/.cache/huggingface \
  -e HF_ENDPOINT=https://hf-mirror.com \
  -e HF_HUB_DISABLE_XET=1 \
  -e IMAGINAIRE_OUTPUT_ROOT=/workspace/outputs/imaginaire \
  cosmos-gr1-lora bash -lc '
CUDA_VISIBLE_DEVICES=4 torchrun --nproc_per_node=1 --master_port=12341 -m scripts.train \
  --config=cosmos_predict2/_src/predict2/configs/video2world/config.py -- \
  experiment=predict2_lora_training_2b_groot_gr1_480_blog_aligned \
  trainer.max_iter=2 \
  checkpoint.save_iter=1 \
  job.wandb_mode=disabled
'
```

## Four-GPU Training

```bash
docker exec -e HF_TOKEN="$HF_TOKEN" \
  -e HF_HOME=/workspace/.cache/huggingface \
  -e HF_ENDPOINT=https://hf-mirror.com \
  -e HF_HUB_DISABLE_XET=1 \
  -e IMAGINAIRE_OUTPUT_ROOT=/workspace/outputs/imaginaire \
  cosmos-gr1-lora bash -lc '
CUDA_VISIBLE_DEVICES=4,5,6,7 torchrun --nproc_per_node=4 --master_port=12341 -m scripts.train \
  --config=cosmos_predict2/_src/predict2/configs/video2world/config.py -- \
  experiment=predict2_lora_training_2b_groot_gr1_480_blog_aligned \
  job.wandb_mode=disabled
'
```

To run DoRA:

```bash
model.config.use_dora=True
```

append that override to the smoke or 4-GPU training command.

## Checkpoint Conversion

```bash
docker exec -e IMAGINAIRE_OUTPUT_ROOT=/workspace/outputs/imaginaire \
  cosmos-gr1-lora bash -lc '
CHECKPOINTS_DIR=${IMAGINAIRE_OUTPUT_ROOT}/cosmos_predict_v2p5/lora/2b_groot_gr1_480_blog_aligned/checkpoints
CHECKPOINT_ITER=$(cat "$CHECKPOINTS_DIR/latest_checkpoint.txt")
CHECKPOINT_DIR="$CHECKPOINTS_DIR/$CHECKPOINT_ITER"
python scripts/convert_distcp_to_pt.py "$CHECKPOINT_DIR/model" "$CHECKPOINT_DIR"
'
```

## Inference

```bash
docker exec -e HF_TOKEN="$HF_TOKEN" \
  -e HF_HOME=/workspace/.cache/huggingface \
  -e HF_ENDPOINT=https://hf-mirror.com \
  -e HF_HUB_DISABLE_XET=1 \
  -e IMAGINAIRE_OUTPUT_ROOT=/workspace/outputs/imaginaire \
  cosmos-gr1-lora bash -lc '
CHECKPOINTS_DIR=${IMAGINAIRE_OUTPUT_ROOT}/cosmos_predict_v2p5/lora/2b_groot_gr1_480_blog_aligned/checkpoints
CHECKPOINT_ITER=$(cat "$CHECKPOINTS_DIR/latest_checkpoint.txt")
CHECKPOINT_DIR="$CHECKPOINTS_DIR/$CHECKPOINT_ITER"
CUDA_VISIBLE_DEVICES=4,5,6,7 torchrun --nproc_per_node=4 examples/inference.py \
  -i assets/sample_gr00t_dreams_gr1/gr00t_image2world.json \
  -o outputs/gr00t_gr1_lora_blog_aligned \
  --checkpoint-path "$CHECKPOINT_DIR/model_ema_bf16.pt" \
  --experiment predict2_lora_training_2b_groot_gr1_480_blog_aligned
'
```
````

- [ ] **Step 2: Check markdown for accidental placeholders**

Run:

```bash
python - <<'PY'
from pathlib import Path

needles = ["TB" + "D", "TO" + "DO", "PLACE" + "HOLDER", "FIX" + "ME", "?" * 2]
text = Path("docs/post-training_video2world_gr00t_lora.md").read_text()
matches = [needle for needle in needles if needle in text]
if matches:
    raise SystemExit(f"placeholder terms found: {matches}")
PY
```

Expected: no output and exit code 0.

- [ ] **Step 3: Commit the guide**

```bash
git add docs/post-training_video2world_gr00t_lora.md
git commit -m "docs: add GR1 LoRA Docker training guide"
```

### Task 4: Link the Guide from Existing Docs

**Files:**
- Modify: `docs/post-training.md`
- Modify: `README.md`

- [ ] **Step 1: Update `docs/post-training.md`**

Add this bullet under "Post-training Examples":

```markdown
- [Video2World LoRA Post-training for GR1 Robot Video](./post-training_video2world_gr00t_lora.md)
```

- [ ] **Step 2: Update `README.md`**

In the Post-Training list near the existing DreamGen Bench entry, add:

```markdown
  * [Video2World GR1 LoRA](docs/post-training_video2world_gr00t_lora.md)
```

- [ ] **Step 3: Verify links resolve locally**

Run:

```bash
test -f docs/post-training_video2world_gr00t_lora.md
rg -n "post-training_video2world_gr00t_lora.md" README.md docs/post-training.md
```

Expected: `test` exits 0, and `rg` prints one hit in each file.

- [ ] **Step 4: Commit the links**

```bash
git add README.md docs/post-training.md
git commit -m "docs: link GR1 LoRA post-training guide"
```

### Task 5: Verify Without GPUs

**Files:**
- Verify: `cosmos_predict2/experiments/base/groot_lora.py`
- Verify: `cosmos_predict2/experiments/base/groot_lora_test.py`
- Verify: `docs/post-training_video2world_gr00t_lora.md`

- [ ] **Step 1: Run focused Python tests inside Docker**

Run:

```bash
docker exec -e HF_HOME=/workspace/.cache/huggingface \
  -e HF_ENDPOINT=https://hf-mirror.com \
  -e HF_HUB_DISABLE_XET=1 \
  cosmos-gr1-lora bash -lc \
  'pytest cosmos_predict2/experiments/base/groot_lora_test.py -q'
```

Expected:

```text
1 passed
```

- [ ] **Step 2: Run import/compile checks**

Run:

```bash
docker exec cosmos-gr1-lora bash -lc \
  'python -m py_compile cosmos_predict2/experiments/base/groot_lora.py cosmos_predict2/experiments/base/groot_lora_test.py'
```

Expected: no output and exit code 0.

- [ ] **Step 3: Run config composition with DoRA override**

Run:

```bash
docker exec -e HF_HOME=/workspace/.cache/huggingface \
  -e HF_ENDPOINT=https://hf-mirror.com \
  -e HF_HUB_DISABLE_XET=1 \
  cosmos-gr1-lora bash -lc \
  'python - <<'"'"'PY'"'"'
from cosmos_predict2._src.imaginaire.utils.config_helper import override
from cosmos_predict2._src.predict2.configs.video2world.config import make_config

config = make_config()
config = override(
    config,
    [
        "--",
        "experiment=predict2_lora_training_2b_groot_gr1_480_blog_aligned",
        "model.config.use_dora=True",
    ],
)
assert config.model.config.use_lora is True
assert config.model.config.use_dora is True
print("dora override ok")
PY'
```

Expected:

```text
dora override ok
```

- [ ] **Step 4: Check docs placeholders**

Run:

```bash
python - <<'PY'
from pathlib import Path

needles = ["TB" + "D", "TO" + "DO", "PLACE" + "HOLDER", "FIX" + "ME", "?" * 2]
paths = [
    Path("docs/post-training_video2world_gr00t_lora.md"),
    Path("docs/superpowers/specs/2026-06-09-gr1-lora-blog-aligned-design.md"),
]
matches = {}
for path in paths:
    text = path.read_text()
    found = [needle for needle in needles if needle in text]
    if found:
        matches[str(path)] = found
if matches:
    raise SystemExit(f"placeholder terms found: {matches}")
PY
```

Expected: no output and exit code 0.

- [ ] **Step 5: Commit any verification fixes**

If Tasks 5.1-5.4 required edits:

```bash
git add cosmos_predict2/experiments/base/groot_lora.py cosmos_predict2/experiments/base/groot_lora_test.py docs/post-training_video2world_gr00t_lora.md README.md docs/post-training.md
git commit -m "fix: stabilize GR1 LoRA recipe verification"
```

If no edits were required, skip this commit.

### Task 6: Run the Dataset and Single-GPU Chain

**Files:**
- Verify runtime outputs only; do not commit datasets, checkpoints, or generated videos.

- [ ] **Step 1: Confirm `.gitignore` excludes runtime outputs**

Run:

```bash
git check-ignore datasets/benchmark_train/gr1/videos/example.mp4 outputs/imaginaire/example || true
```

Expected: paths should be ignored or the command may print nothing for paths not covered by current ignore rules. If output directories are not ignored, do not add runtime files to git.

- [ ] **Step 2: Download and preprocess GR1 in Docker**

Run:

```bash
docker exec -e HF_TOKEN="$HF_TOKEN" \
  -e HF_HOME=/workspace/.cache/huggingface \
  -e HF_ENDPOINT=https://hf-mirror.com \
  -e HF_HUB_DISABLE_XET=1 \
  cosmos-gr1-lora bash -lc '
hf download nvidia/PhysicalAI-Robotics-GR00T-GR1 \
  --repo-type dataset \
  --local-dir datasets/benchmark_train/hf_gr1 \
  --include "*.mp4*" "metadata.csv"
mkdir -p datasets/benchmark_train/gr1/videos
mv datasets/benchmark_train/hf_gr1/gr1/*.mp4 datasets/benchmark_train/gr1/videos/ || true
mv datasets/benchmark_train/hf_gr1/metadata.csv datasets/benchmark_train/gr1/ || true
python -m scripts.create_prompts_for_gr1_dataset \
  --dataset_path datasets/benchmark_train/gr1 \
  --meta_csv datasets/benchmark_train/gr1/metadata.csv
python - <<'"'"'PY'"'"'
from pathlib import Path

root = Path("datasets/benchmark_train/gr1")
videos = sorted((root / "videos").glob("*.mp4"))
metas = sorted((root / "metas").glob("*.txt"))
assert videos, "no GR1 videos found"
assert metas, "no GR1 prompt files found"
print(f"videos={len(videos)} metas={len(metas)}")
PY
'
```

Expected: prints nonzero `videos=` and `metas=` counts.

- [ ] **Step 3: Run the single-GPU smoke test on GPU 4**

Run:

```bash
docker exec -e HF_TOKEN="$HF_TOKEN" \
  -e HF_HOME=/workspace/.cache/huggingface \
  -e HF_ENDPOINT=https://hf-mirror.com \
  -e HF_HUB_DISABLE_XET=1 \
  -e IMAGINAIRE_OUTPUT_ROOT=/workspace/outputs/imaginaire \
  cosmos-gr1-lora bash -lc '
CUDA_VISIBLE_DEVICES=4 torchrun --nproc_per_node=1 --master_port=12341 -m scripts.train \
  --config=cosmos_predict2/_src/predict2/configs/video2world/config.py -- \
  experiment=predict2_lora_training_2b_groot_gr1_480_blog_aligned \
  trainer.max_iter=2 \
  checkpoint.save_iter=1 \
  job.wandb_mode=disabled
'
```

Expected:

- Training reaches "Done with training."
- `outputs/imaginaire/cosmos_predict_v2p5/lora/2b_groot_gr1_480_blog_aligned/checkpoints/latest_checkpoint.txt` exists.
- An `iter_000000002/model` DCP directory exists.

- [ ] **Step 4: Convert the smoke checkpoint**

Run:

```bash
docker exec -e IMAGINAIRE_OUTPUT_ROOT=/workspace/outputs/imaginaire \
  cosmos-gr1-lora bash -lc '
CHECKPOINTS_DIR=${IMAGINAIRE_OUTPUT_ROOT}/cosmos_predict_v2p5/lora/2b_groot_gr1_480_blog_aligned/checkpoints
CHECKPOINT_ITER=$(cat "$CHECKPOINTS_DIR/latest_checkpoint.txt")
CHECKPOINT_DIR="$CHECKPOINTS_DIR/$CHECKPOINT_ITER"
python scripts/convert_distcp_to_pt.py "$CHECKPOINT_DIR/model" "$CHECKPOINT_DIR"
test -f "$CHECKPOINT_DIR/model_ema_bf16.pt"
ls -lh "$CHECKPOINT_DIR"/model*.pt
'
```

Expected: `model.pt`, `model_ema_fp32.pt`, and `model_ema_bf16.pt` are listed.

- [ ] **Step 5: Commit only source/doc changes**

Run:

```bash
git status --short
```

Expected: source/doc changes are already committed; datasets, checkpoints, and outputs are untracked or ignored. Do not commit runtime artifacts.

### Task 7: Prepare the 4-GPU Command for User Approval

**Files:**
- No source changes.

- [ ] **Step 1: Report the exact 4-GPU command**

Use this command after the smoke test succeeds:

```bash
docker exec -e HF_TOKEN="$HF_TOKEN" \
  -e HF_HOME=/workspace/.cache/huggingface \
  -e HF_ENDPOINT=https://hf-mirror.com \
  -e HF_HUB_DISABLE_XET=1 \
  -e IMAGINAIRE_OUTPUT_ROOT=/workspace/outputs/imaginaire \
  cosmos-gr1-lora bash -lc '
CUDA_VISIBLE_DEVICES=4,5,6,7 torchrun --nproc_per_node=4 --master_port=12341 -m scripts.train \
  --config=cosmos_predict2/_src/predict2/configs/video2world/config.py -- \
  experiment=predict2_lora_training_2b_groot_gr1_480_blog_aligned \
  job.wandb_mode=disabled
'
```

Expected: do not launch this full run until the user explicitly approves moving from smoke to full training.

- [ ] **Step 2: Record smoke evidence in the final status**

Include:

- config test result
- dataset video/prompt counts
- smoke training result
- checkpoint path
- conversion result
- whether any command required network/proxy adjustment

## Self-Review Checklist

- Spec coverage: Tasks cover the new Hydra experiment, Docker-first usage, data preparation, single-GPU smoke, 4-GPU command, DCP conversion, inference guide, and DoRA override.
- Placeholder scan: no placeholder terms or vague testing steps.
- Type consistency: experiment name, job path, checkpoint path, and model config fields match across test, experiment, docs, and commands.

# Video2World LoRA Post-training for GR1 Robot Video

This guide runs a repository-native Hydra LoRA recipe for GR1 robot video generation while aligning the main training choices from the Hugging Face/NVIDIA Cosmos Predict2.5 LoRA/DoRA robot video blog.

The training entrypoint is still `scripts.train`; this guide does not use Diffusers or Accelerate for training.

## Docker Environment

Use the persistent NGC container route from `DEV_NOTES.md`:

```bash
REPO_ROOT=${REPO_ROOT:-$PWD}
DOCKER_HTTP_PROXY=${DOCKER_HTTP_PROXY:-http://127.0.0.1:52140}
DOCKER_HTTPS_PROXY=${DOCKER_HTTPS_PROXY:-$DOCKER_HTTP_PROXY}
DOCKER_NO_PROXY=${DOCKER_NO_PROXY:-localhost,127.0.0.1,::1}
PIP_INDEX_URL=${PIP_INDEX_URL:-https://mirrors.aliyun.com/pypi/simple/}
PIP_TRUSTED_HOST=${PIP_TRUSTED_HOST:-mirrors.aliyun.com}
UV_DEFAULT_INDEX=${UV_DEFAULT_INDEX:-https://mirrors.aliyun.com/pypi/simple/}
APT_MIRROR=${APT_MIRROR:-https://mirrors.aliyun.com/ubuntu}

docker run -d --name cosmos --init --gpus all --ipc=host \
  --ulimit memlock=-1 --ulimit stack=67108864 --network=host \
  -e HTTP_PROXY="$DOCKER_HTTP_PROXY" \
  -e HTTPS_PROXY="$DOCKER_HTTPS_PROXY" \
  -e NO_PROXY="$DOCKER_NO_PROXY" \
  -e PIP_INDEX_URL="$PIP_INDEX_URL" \
  -e PIP_TRUSTED_HOST="$PIP_TRUSTED_HOST" \
  -e UV_DEFAULT_INDEX="$UV_DEFAULT_INDEX" \
  -e APT_MIRROR="$APT_MIRROR" \
  -v "$REPO_ROOT":/workspace \
  -w /workspace \
  nvcr.io/nvidia/pytorch:25.09-py3 sleep infinity
```

The commands below keep the locally validated network mirror and GPU IDs. For
another host, change `HF_ENDPOINT`, remove proxy settings if unnecessary, and
replace GPU IDs `4` and `4,5,6,7` with the devices reserved for the run.

`--init` runs the container under a minimal init (tini) as PID 1 so that exited
`torchrun`/python workers are reaped instead of piling up as zombie (`<defunct>`)
processes. Without it, `sleep infinity` becomes PID 1 and never calls `wait()`,
so each training run leaves zombies behind. If an existing container was started
without `--init` and has accumulated zombies, snapshot it with
`docker commit <id> cosmos:snap`, then `docker rm -f <id>` and recreate
from `cosmos:snap` using the command above (the `/workspace` bind mount
keeps code, data, and checkpoints; the snapshot keeps the installed deps).

Install dependencies in the container:

```bash
docker exec cosmos bash -lc '
set -euo pipefail

python -m pip config set global.index-url "$PIP_INDEX_URL"
python -m pip config set global.trusted-host "$PIP_TRUSTED_HOST"

if [ -f /etc/apt/sources.list ]; then
  sed -i -E "s#https?://[^ ]+/(ubuntu|ubuntu-ports)#$APT_MIRROR#g" /etc/apt/sources.list
fi
if [ -d /etc/apt/sources.list.d ]; then
  find /etc/apt/sources.list.d -type f \( -name "*.list" -o -name "*.sources" \) -print0 \
    | xargs -0 -r sed -i -E "s#https?://[^ ]+/(ubuntu|ubuntu-ports)#$APT_MIRROR#g"
fi

pip install --no-deps -e packages/cosmos-cuda -e packages/cosmos-oss -e packages/cosmos-gradio -e .
UV_HTTP_TIMEOUT=1800 uv pip install --system --break-system-packages \
  -e packages/cosmos-cuda -e packages/cosmos-oss -e packages/cosmos-gradio -e .
UV_HTTP_TIMEOUT=1800 uv pip install --system --break-system-packages peft==0.17.1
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
  -e HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}" \
  -e HF_HUB_DISABLE_XET=1 \
  -e IMAGINAIRE_OUTPUT_ROOT=/workspace/outputs/imaginaire \
  cosmos bash -lc '<command>'
```

## Data

```bash
docker exec -e HF_TOKEN="$HF_TOKEN" \
  -e HF_HOME=/workspace/.cache/huggingface \
  -e HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}" \
  -e HF_HUB_DISABLE_XET=1 \
  cosmos bash -lc '
set -euo pipefail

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

python - <<PY
from pathlib import Path

videos = sorted(Path("datasets/benchmark_train/gr1/videos").glob("*.mp4"))
metas = sorted(Path("datasets/benchmark_train/gr1/metas").glob("*.txt"))
print(f"videos={len(videos)} metas={len(metas)}")
if not videos:
    raise SystemExit("no mp4 videos found under datasets/benchmark_train/gr1/videos")
if not metas:
    raise SystemExit("no prompt txt files found under datasets/benchmark_train/gr1/metas")
video_stems = {path.stem for path in videos}
meta_stems = {path.stem for path in metas}
missing_metas = sorted(video_stems - meta_stems)
orphan_metas = sorted(meta_stems - video_stems)
if missing_metas:
    print(f"missing_metas={missing_metas[:5]}")
    raise SystemExit("missing prompt files for downloaded videos")
if orphan_metas:
    print(f"orphan_metas={orphan_metas[:5]}")
PY
'
```

Expected dataset layout:

```text
datasets/benchmark_train/gr1/
├── metadata.csv
├── metas/
│   └── *.txt
├── reason1_embeddings/
│   └── *.pt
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
- Text conditioning: offline Reason1/Qwen full-concat embeddings from `datasets/benchmark_train/gr1/reason1_embeddings`.
- LoRA: rank 32, alpha 32.
- DoRA: off by default; enable with `model.config.use_dora=True`.
- 4-GPU run length: `trainer.max_iter=11500`.
- Checkpoint interval: `checkpoint.save_iter=2300`.

## GR1 Reason1 Embedding Cache

GR1 LoRA experiments default to offline Reason1 embeddings. Generate this cache before
running smoke tests or training. The cache writes one `.pt` file per video under
`datasets/benchmark_train/gr1/reason1_embeddings`.

```bash
docker exec -e HF_HOME=/workspace/.cache/huggingface \
  -e HF_ENDPOINT=https://hf-mirror.com \
  -e HF_HUB_DISABLE_XET=1 \
  cosmos bash -lc '
set -euo pipefail
cd /workspace

CUDA_VISIBLE_DEVICES=4 python -m scripts.cache_reason1_embeddings_for_gr1_dataset \
  --dataset-dir datasets/benchmark_train/gr1 \
  --output-dir reason1_embeddings \
  --batch-size 1
'
```

## Single-GPU Smoke Test

```bash
docker exec -e HF_TOKEN="$HF_TOKEN" \
  -e HF_HOME=/workspace/.cache/huggingface \
  -e HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}" \
  -e HF_HUB_DISABLE_XET=1 \
  -e IMAGINAIRE_OUTPUT_ROOT=/workspace/outputs/imaginaire \
  cosmos bash -lc '
set -euo pipefail

CUDA_VISIBLE_DEVICES=4 torchrun --nproc_per_node=1 --master_port=12341 -m scripts.train \
  --config=cosmos_predict2/_src/predict2/configs/video2world/config.py -- \
  experiment=predict2_lora_training_2b_groot_gr1_480_blog_aligned \
  trainer.max_iter=2 \
  checkpoint.save_iter=1 \
  job.wandb_mode=disabled
'
```

## GR1/Reason PhysToken two-step smoke (raw-space injection)

```bash
docker exec -e HF_HOME=/workspace/.cache/huggingface \
  -e HF_ENDPOINT=https://hf-mirror.com \
  -e HF_HUB_DISABLE_XET=1 \
  -e IMAGINAIRE_OUTPUT_ROOT=/workspace/outputs/imaginaire_phys_smoke_$(date +%Y%m%d_%H%M%S) \
  cosmos bash -lc '
set -euo pipefail
cd /workspace
git config --global --add safe.directory /workspace
LOCAL_CKPT=/workspace/.cache/huggingface/hub/models--nvidia--Cosmos-Predict2.5-2B/snapshots/15a82a2ec231bc318692aa0456a36537c806e7d4/base/post-trained/81edfebe-bd6a-4039-8c1d-737df1a790bf_ema_bf16.pt
CUDA_VISIBLE_DEVICES=4 torchrun --nproc_per_node=1 --master_port=12344 -m scripts.train \
  --config=cosmos_predict2/_src/predict2/configs/video2world/config.py -- \
  experiment=predict2_lora_training_2b_groot_gr1_480_phys_token \
  trainer.max_iter=2 \
  checkpoint.save_iter=1 \
  job.wandb_mode=disabled \
  checkpoint.load_path=\"$LOCAL_CKPT\"
'
```

## Four-GPU Training

Run this only after the single-GPU smoke test succeeds.
The smoke test writes to the same experiment directory, so move or remove
`/workspace/outputs/imaginaire/cosmos_predict_v2p5/lora/2b_groot_gr1_480_blog_aligned`
or use a different `IMAGINAIRE_OUTPUT_ROOT` before the full run if you do not
want to resume from the 2-step smoke checkpoint.

```bash
docker exec -e HF_TOKEN="$HF_TOKEN" \
  -e HF_HOME=/workspace/.cache/huggingface \
  -e HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}" \
  -e HF_HUB_DISABLE_XET=1 \
  -e IMAGINAIRE_OUTPUT_ROOT=/workspace/outputs/imaginaire \
  cosmos bash -lc '
set -euo pipefail

CUDA_VISIBLE_DEVICES=4,5,6,7 torchrun --nproc_per_node=4 --master_port=12341 -m scripts.train \
  --config=cosmos_predict2/_src/predict2/configs/video2world/config.py -- \
  experiment=predict2_lora_training_2b_groot_gr1_480_blog_aligned \
  job.wandb_mode=disabled
'
```

For DoRA, replace the final `job.wandb_mode=disabled` line in either training command with:

```bash
  job.wandb_mode=disabled \
  model.config.use_dora=True
```

## Checkpoint Conversion

```bash
docker exec -e IMAGINAIRE_OUTPUT_ROOT=/workspace/outputs/imaginaire \
  cosmos bash -lc '
set -euo pipefail

CHECKPOINTS_DIR=${IMAGINAIRE_OUTPUT_ROOT}/cosmos_predict_v2p5/lora/2b_groot_gr1_480_blog_aligned/checkpoints
CHECKPOINT_ITER=$(cat "$CHECKPOINTS_DIR/latest_checkpoint.txt")
CHECKPOINT_DIR="$CHECKPOINTS_DIR/$CHECKPOINT_ITER"
python scripts/convert_distcp_to_pt.py "$CHECKPOINT_DIR/model" "$CHECKPOINT_DIR"
test -f "$CHECKPOINT_DIR/model_ema_bf16.pt"
'
```

## Inference

```bash
docker exec -e HF_TOKEN="$HF_TOKEN" \
  -e HF_HOME=/workspace/.cache/huggingface \
  -e HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}" \
  -e HF_HUB_DISABLE_XET=1 \
  -e IMAGINAIRE_OUTPUT_ROOT=/workspace/outputs/imaginaire \
  cosmos bash -lc '
set -euo pipefail

CHECKPOINTS_DIR=${IMAGINAIRE_OUTPUT_ROOT}/cosmos_predict_v2p5/lora/2b_groot_gr1_480_blog_aligned/checkpoints
CHECKPOINT_ITER=$(cat "$CHECKPOINTS_DIR/latest_checkpoint.txt")
CHECKPOINT_DIR="$CHECKPOINTS_DIR/$CHECKPOINT_ITER"
CUDA_VISIBLE_DEVICES=4,5,6,7 torchrun --nproc_per_node=4 examples/inference.py \
  -i assets/sample_gr00t_dreams_gr1/gr00t_image2world.json \
  -o outputs/gr00t_gr1_lora_blog_aligned \
  --checkpoint-path "$CHECKPOINT_DIR/model_ema_bf16.pt" \
  --experiment predict2_lora_training_2b_groot_gr1_480_blog_aligned \
  --inference-type=video2world \
  --input-path /workspace/datasets/benchmark_train/gr1/videos/41.mp4
'
```

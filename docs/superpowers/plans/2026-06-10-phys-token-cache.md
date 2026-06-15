# PhysToken Cache Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build the offline PhysToken cache path and dataset loading contract for GR00T LoRA.

**Architecture:** Generate Qwen-VL `basic_info` final-layer generated-token decoder states outside Cosmos training, save one `.pt` cache file per video basename, and let `VideoDataset` optionally load `phys_decoder_states` when `phys_cache_dir` is configured. This plan does not implement model injection or the resampler.

**Tech Stack:** Python, PyTorch, Transformers Qwen2.5-VL, qwen-vl-utils, decord, PIL, pytest.

---

## Execution Boundary

Run implementation, tests, and smoke checks inside the documented Cosmos Docker container, not in a new host virtual environment:

```bash
docker exec -e CUDA_VISIBLE_DEVICES=0 cosmos-gr1-lora bash -lc 'cd /workspace && <command>'
```

For targeted pytest commands in this repository, use `-o addopts=""` if the container pytest install does not support repository-level `addopts`.

GPU smoke tests use GPU0 unless the user explicitly reserves another device.

---

## File Structure

- Modify `cosmos_predict2/_src/predict2/datasets/local_datasets/dataset_video.py`: optional cache filtering and `phys_decoder_states` loading.
- Create `cosmos_predict2/_src/predict2/datasets/local_datasets/dataset_video_phys_cache_test.py`: dataset cache tests.
- Create `scripts/cache_phys_tokens.py`: offline cache generator.

---

### Task 1: Add Dataset PhysToken Cache Loading

**Files:**
- Modify: `cosmos_predict2/_src/predict2/datasets/local_datasets/dataset_video.py`
- Test: `cosmos_predict2/_src/predict2/datasets/local_datasets/dataset_video_phys_cache_test.py`

- [ ] **Step 1: Write dataset tests**

Create `cosmos_predict2/_src/predict2/datasets/local_datasets/dataset_video_phys_cache_test.py`:

```python
from pathlib import Path

import numpy as np
import pytest
import torch

from cosmos_predict2._src.predict2.datasets.local_datasets import dataset_video


def _write_minimal_mp4(path: Path) -> None:
    imageio = pytest.importorskip("imageio.v3")
    frames = np.zeros((96, 64, 64, 3), dtype=np.uint8)
    imageio.imwrite(path, frames, fps=16)


def test_video_dataset_loads_phys_decoder_states(tmp_path: Path):
    dataset_dir = tmp_path / "gr1"
    videos_dir = dataset_dir / "videos"
    metas_dir = dataset_dir / "metas"
    cache_dir = dataset_dir / "phys_cache"
    videos_dir.mkdir(parents=True)
    metas_dir.mkdir()
    cache_dir.mkdir()

    _write_minimal_mp4(videos_dir / "sample_a.mp4")
    (metas_dir / "sample_a.txt").write_text("pick up the object")

    decoder_states = torch.randn(7, 2048, dtype=torch.bfloat16)
    torch.save(
        {
            "decoder_states": decoder_states,
            "generated_token_ids": torch.arange(7),
            "generated_text": "Name: object",
            "frame_index": 0,
            "source_video": "videos/sample_a.mp4",
        },
        cache_dir / "sample_a.pt",
    )

    dataset = dataset_video.VideoDataset(
        dataset_dir=str(dataset_dir),
        num_frames=93,
        video_size=(432, 768),
        phys_cache_dir="phys_cache",
    )

    item = dataset[0]

    assert "phys_decoder_states" in item
    assert torch.equal(item["phys_decoder_states"], decoder_states)


def test_video_dataset_filters_missing_phys_cache(tmp_path: Path):
    dataset_dir = tmp_path / "gr1"
    videos_dir = dataset_dir / "videos"
    metas_dir = dataset_dir / "metas"
    cache_dir = dataset_dir / "phys_cache"
    videos_dir.mkdir(parents=True)
    metas_dir.mkdir()
    cache_dir.mkdir()

    _write_minimal_mp4(videos_dir / "has_cache.mp4")
    _write_minimal_mp4(videos_dir / "missing_cache.mp4")
    (metas_dir / "has_cache.txt").write_text("caption")
    (metas_dir / "missing_cache.txt").write_text("caption")
    torch.save(
        {
            "decoder_states": torch.randn(5, 2048),
            "generated_token_ids": torch.arange(5),
            "generated_text": "Name: object",
            "frame_index": 0,
            "source_video": "videos/has_cache.mp4",
        },
        cache_dir / "has_cache.pt",
    )

    dataset = dataset_video.VideoDataset(
        dataset_dir=str(dataset_dir),
        num_frames=93,
        video_size=(432, 768),
        phys_cache_dir="phys_cache",
    )

    assert len(dataset) == 1
    assert Path(dataset.video_paths[0]).name == "has_cache.mp4"
```

- [ ] **Step 2: Run tests to verify they fail**

Run:

```bash
pytest cosmos_predict2/_src/predict2/datasets/local_datasets/dataset_video_phys_cache_test.py -q
```

Expected: FAIL because `VideoDataset.__init__` does not accept `phys_cache_dir`.

- [ ] **Step 3: Add `phys_cache_dir` constructor support**

In `cosmos_predict2/_src/predict2/datasets/local_datasets/dataset_video.py`, keep the existing `Path` import and add this constructor parameter:

```python
phys_cache_dir: Optional[str] = None,
```

After `self.video_paths` is populated and sorted, add:

```python
        self.phys_cache_dir = None
        self.phys_cache_paths: dict[str, Path] = {}
        if phys_cache_dir is not None:
            phys_cache_path = Path(phys_cache_dir)
            if not phys_cache_path.is_absolute():
                phys_cache_path = Path(self.dataset_dir) / phys_cache_path
            self.phys_cache_dir = phys_cache_path
            kept_video_paths = []
            skipped_video_paths = []
            for video_path in self.video_paths:
                video_basename = os.path.basename(video_path).replace(".mp4", "")
                cache_path = self.phys_cache_dir / f"{video_basename}.pt"
                if cache_path.exists():
                    kept_video_paths.append(video_path)
                    self.phys_cache_paths[video_basename] = cache_path
                else:
                    skipped_video_paths.append(video_path)
            self.video_paths = kept_video_paths
            log.info(
                f"PhysToken cache enabled: kept {len(kept_video_paths)} videos and skipped "
                f"{len(skipped_video_paths)} videos without cache under {self.phys_cache_dir}"
            )
```

- [ ] **Step 4: Load cache in `__getitem__`**

In `__getitem__`, after `data["ai_caption"] = caption`, add:

```python
            if self.phys_cache_dir is not None:
                cache = torch.load(self.phys_cache_paths[video_basename], map_location="cpu")
                data["phys_decoder_states"] = cache["decoder_states"]
```

- [ ] **Step 5: Run dataset tests**

Run:

```bash
pytest cosmos_predict2/_src/predict2/datasets/local_datasets/dataset_video_phys_cache_test.py -q
```

Expected: PASS.

- [ ] **Step 6: Commit**

Do not commit unless the user explicitly requests commits. When commits are requested, use:

```bash
git add cosmos_predict2/_src/predict2/datasets/local_datasets/dataset_video.py cosmos_predict2/_src/predict2/datasets/local_datasets/dataset_video_phys_cache_test.py
git commit -m "feat: load cached PhysToken decoder states"
```

---

### Task 2: Add Offline Cache Script

**Files:**
- Create: `scripts/cache_phys_tokens.py`

- [ ] **Step 1: Create cache script**

Create `scripts/cache_phys_tokens.py`:

```python
import argparse
import json
from pathlib import Path

import torch
from decord import VideoReader, cpu
from PIL import Image
from qwen_vl_utils import process_vision_info
from transformers import AutoConfig, AutoProcessor, Qwen2_5_VLForConditionalGeneration


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-dir", required=True)
    parser.add_argument("--modelpath", required=True)
    parser.add_argument("--prompt-path", default="third_party/PhysX-Omni/dataset/example_64_finetune_rle.txt")
    parser.add_argument("--cache-dir", default="phys_cache")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def load_first_frame(video_path: Path) -> Image.Image:
    reader = VideoReader(str(video_path), ctx=cpu(0), num_threads=2)
    frame = reader[0].asnumpy()
    del reader
    return Image.fromarray(frame).resize((512, 512), Image.LANCZOS).convert("RGB")


def stack_generated_last_layer_hidden_states(hidden_states) -> torch.Tensor:
    generated_states = []
    for step_hidden_states in hidden_states:
        last_layer = step_hidden_states[-1]
        generated_states.append(last_layer[:, -1, :])
    return torch.cat(generated_states, dim=0)


def build_messages(image: Image.Image, prompt: str):
    return [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": prompt},
            ],
        }
    ]


def generate_cache(model, processor, image: Image.Image, prompt: str):
    messages = build_messages(image, prompt)
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    image_inputs, video_inputs = process_vision_info(messages)
    inputs = processor(
        text=[text],
        images=image_inputs,
        videos=video_inputs,
        padding=True,
        return_tensors="pt",
    ).to(model.device)
    input_len = inputs.input_ids.shape[1]
    outputs = model.generate(
        **inputs,
        do_sample=False,
        temperature=0,
        max_length=32768,
        return_dict_in_generate=True,
        output_hidden_states=True,
    )
    generated_token_ids = outputs.sequences[0, input_len:].detach().cpu()
    decoder_states = stack_generated_last_layer_hidden_states(outputs.hidden_states).detach().cpu()
    generated_text = processor.batch_decode(
        [generated_token_ids],
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )[0]
    return decoder_states, generated_token_ids, generated_text


def main():
    args = parse_args()
    dataset_dir = Path(args.dataset_dir)
    cache_dir = Path(args.cache_dir)
    if not cache_dir.is_absolute():
        cache_dir = dataset_dir / cache_dir
    cache_dir.mkdir(parents=True, exist_ok=True)
    failed_path = dataset_dir / "phys_cache_failed.jsonl"
    prompt = Path(args.prompt_path).read_text(encoding="utf-8")

    config = AutoConfig.from_pretrained(args.modelpath)
    text_config = getattr(config, "text_config", config)
    print(f"PhysX-Omni/Qwen hidden_size: {text_config.hidden_size}")

    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        args.modelpath,
        torch_dtype=torch.bfloat16,
        attn_implementation="flash_attention_2",
        device_map="auto",
    )
    processor = AutoProcessor.from_pretrained(args.modelpath)

    attempted = 0
    cached = 0
    skipped_existing = 0
    failed = 0
    video_paths = sorted((dataset_dir / "videos").glob("*.mp4"))
    with failed_path.open("a", encoding="utf-8") as failed_file:
        for video_path in video_paths:
            basename = video_path.stem
            cache_path = cache_dir / f"{basename}.pt"
            if cache_path.exists() and not args.overwrite:
                skipped_existing += 1
                continue
            if args.limit is not None and attempted >= args.limit:
                break
            attempted += 1
            try:
                image = load_first_frame(video_path)
                decoder_states, generated_token_ids, generated_text = generate_cache(model, processor, image, prompt)
                torch.save(
                    {
                        "decoder_states": decoder_states,
                        "generated_token_ids": generated_token_ids,
                        "generated_text": generated_text,
                        "frame_index": 0,
                        "source_video": str(video_path.relative_to(dataset_dir)),
                    },
                    cache_path,
                )
                cached += 1
            except Exception as exc:
                failed += 1
                failed_file.write(json.dumps({"video": str(video_path), "error": str(exc)}) + "\n")
                failed_file.flush()

    print(f"processed: {attempted}")
    print(f"cached: {cached}")
    print(f"skipped_existing: {skipped_existing}")
    print(f"failed: {failed}")


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Smoke test help output**

Run:

```bash
python scripts/cache_phys_tokens.py --help
```

Expected: PASS and argparse prints `--dataset-dir`, `--modelpath`, `--limit`, and `--overwrite`.

- [ ] **Step 3: Generate one cache file**

Run inside the environment that has PhysX-Omni dependencies and model weights:

```bash
python scripts/cache_phys_tokens.py \
  --dataset-dir datasets/benchmark_train/gr1 \
  --modelpath "$PHYSOMNI_MODEL_PATH" \
  --limit 1
```

Expected: prints `PhysX-Omni/Qwen hidden_size: N`, creates one `datasets/benchmark_train/gr1/phys_cache/{basename}.pt` file, and records failures in `datasets/benchmark_train/gr1/phys_cache_failed.jsonl` if generation fails.

- [ ] **Step 4: Inspect generated cache**

Run:

```bash
python -c "import torch, glob; p=glob.glob('datasets/benchmark_train/gr1/phys_cache/*.pt')[0]; x=torch.load(p, map_location='cpu'); print(p); print(x.keys()); print(x['decoder_states'].shape, x['decoder_states'].dtype); print(x['generated_token_ids'].shape)"
```

Expected: `decoder_states` has shape `[T_gen, D_qwen]`, dtype is not `torch.float32`, and `generated_token_ids` has shape `[T_gen]`.

- [ ] **Step 5: Commit**

Do not commit unless the user explicitly requests commits. When commits are requested, use:

```bash
git add scripts/cache_phys_tokens.py
git commit -m "feat: add PhysToken cache generation script"
```

---

### Task 3: Cache Path Verification

**Files:**
- No new files.

- [ ] **Step 1: Run fast cache-path tests**

Run:

```bash
pytest cosmos_predict2/_src/predict2/datasets/local_datasets/dataset_video_phys_cache_test.py -q
```

Expected: PASS.

- [ ] **Step 2: Full cache generation after smoke passes**

Run:

```bash
python scripts/cache_phys_tokens.py \
  --dataset-dir datasets/benchmark_train/gr1 \
  --modelpath "$PHYSOMNI_MODEL_PATH"
```

Expected: cache files are generated for all processable GR00T videos; failures are recorded in `datasets/benchmark_train/gr1/phys_cache_failed.jsonl`.

- [ ] **Step 3: Commit**

Do not commit unless the user explicitly requests commits. When commits are requested, use:

```bash
git status --short
git commit -m "test: verify PhysToken cache path"
```

---

## Self-Review

- Spec coverage: This plan covers offline cache generation, deterministic PhysX-Omni settings, cache schema, first-frame processing, failure logging, `--limit`, `--overwrite`, dataset filtering, and `phys_decoder_states` loading.
- Placeholder scan: There are no code placeholders. `$PHYSOMNI_MODEL_PATH` is an environment variable required by the operator.
- Type consistency: Cache files store `decoder_states`; dataset items expose the same tensor as `phys_decoder_states`.

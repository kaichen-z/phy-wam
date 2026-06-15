# All-Layer PhysToken Resampler Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace the legacy final-layer PhysToken resampler with an all-layer resampler that consumes `[B, 28, T_len, 3584]` PhysX-Omni decoder states and emits fixed `[B, 64, 100352]` raw-space PhysTokens.

**Architecture:** The dataset exposes all-layer cache tensors under `phys_decoder_states_all_layers`. The model passes that tensor into a shared-weight 2-block GQA temporal cross-attention resampler with layer-specific learned queries and residual layer mixing. The output is flattened from `[B, 28, 64, 3584]` to `[B, 64, 100352]` and appended before the existing `crossattn_proj`.

**Tech Stack:** PyTorch `nn.Module`, `torch.nn.functional.scaled_dot_product_attention`, existing Cosmos Predict2.5 dataset/model/config tests, pytest.

---

## File Structure

- Modify `cosmos_predict2/_src/predict2/datasets/local_datasets/dataset_video.py`: expose `phys_decoder_states_all_layers` when present while keeping `phys_decoder_states` for legacy/final-layer consumers.
- Modify `cosmos_predict2/_src/predict2/datasets/local_datasets/dataset_video_phys_cache_test.py`: cover all-layer cache loading and final-layer compatibility.
- Replace `cosmos_predict2/_src/predict2/models/phys_token_resampler.py`: implement all-layer shared-weight GQA temporal resampler.
- Modify `cosmos_predict2/_src/predict2/models/phys_token_resampler_test.py`: replace legacy tests with all-layer shape, variable-length, validation, and mixer initialization tests.
- Modify `cosmos_predict2/_src/predict2/models/text2world_model_rectified_flow.py`: instantiate the new resampler and require all-layer cache tensors when the resampler expects them.
- Modify `cosmos_predict2/_src/predict2/models/text2world_model_rectified_flow_phys_token_test.py`: update injection tests to use `phys_decoder_states_all_layers` and cover missing-field errors.
- Modify `cosmos_predict2/experiments/base/groot_lora.py`: update the PhysToken config to the six agreed fields.
- Modify `cosmos_predict2/experiments/base/groot_lora_test.py`: update config assertions.

## Task 1: Expose All-Layer PhysToken Cache States

**Files:**
- Modify: `cosmos_predict2/_src/predict2/datasets/local_datasets/dataset_video.py`
- Test: `cosmos_predict2/_src/predict2/datasets/local_datasets/dataset_video_phys_cache_test.py`

- [ ] **Step 1: Write failing dataset tests**

In `cosmos_predict2/_src/predict2/datasets/local_datasets/dataset_video_phys_cache_test.py`, replace `test_video_dataset_loads_missing_decoder_states_from_all_layer_cache` with:

```python
def test_video_dataset_loads_all_layer_phys_decoder_states(tmp_path: Path):
    dataset_dir = tmp_path / "gr1"
    videos_dir = dataset_dir / "videos"
    metas_dir = dataset_dir / "metas"
    cache_dir = dataset_dir / "phys_cache"
    videos_dir.mkdir(parents=True)
    metas_dir.mkdir()
    cache_dir.mkdir()

    _write_minimal_mp4(videos_dir / "sample_a.mp4")
    (metas_dir / "sample_a.txt").write_text("pick up the object")

    decoder_states_all_layers = torch.randn(28, 7, 3584, dtype=torch.bfloat16)
    torch.save(
        {
            "decoder_states_all_layers": decoder_states_all_layers,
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

    assert "phys_decoder_states_all_layers" in item
    assert "phys_decoder_states" in item
    assert torch.equal(item["phys_decoder_states_all_layers"], decoder_states_all_layers)
    assert torch.equal(item["phys_decoder_states"], decoder_states_all_layers[-1])
```

- [ ] **Step 2: Run the dataset test and verify it fails**

Run:

```bash
python -m pytest cosmos_predict2/_src/predict2/datasets/local_datasets/dataset_video_phys_cache_test.py::test_video_dataset_loads_all_layer_phys_decoder_states -q
```

Expected: FAIL because `phys_decoder_states_all_layers` is not present in the returned item.

- [ ] **Step 3: Implement all-layer cache exposure**

In `cosmos_predict2/_src/predict2/datasets/local_datasets/dataset_video.py`, replace the `if self.phys_cache_dir is not None:` block inside `__getitem__` with:

```python
            if self.phys_cache_dir is not None:
                # PhysToken states are intentionally unpadded; the GR00T LoRA PhysToken path assumes batch_size=1.
                cache = torch.load(self.phys_cache_paths[video_basename], map_location="cpu")
                if "decoder_states_all_layers" in cache:
                    data["phys_decoder_states_all_layers"] = cache["decoder_states_all_layers"]
                if "decoder_states" in cache:
                    data["phys_decoder_states"] = cache["decoder_states"]
                elif "phys_decoder_states_all_layers" in data:
                    data["phys_decoder_states"] = data["phys_decoder_states_all_layers"][-1]
                else:
                    raise RuntimeError(
                        f"PhysToken cache file {self.phys_cache_paths[video_basename]} is missing decoder_states "
                        "and decoder_states_all_layers."
                    )
```

- [ ] **Step 4: Run dataset tests and verify they pass**

Run:

```bash
python -m pytest cosmos_predict2/_src/predict2/datasets/local_datasets/dataset_video_phys_cache_test.py -q
```

Expected: PASS for all dataset PhysToken cache tests.

- [ ] **Step 5: Commit dataset changes**

```bash
git add cosmos_predict2/_src/predict2/datasets/local_datasets/dataset_video.py \
  cosmos_predict2/_src/predict2/datasets/local_datasets/dataset_video_phys_cache_test.py
git commit -m "feat: expose all-layer PhysToken cache states"
```

## Task 2: Implement the All-Layer Shared-Weight Resampler

**Files:**
- Modify: `cosmos_predict2/_src/predict2/models/phys_token_resampler.py`
- Test: `cosmos_predict2/_src/predict2/models/phys_token_resampler_test.py`

- [ ] **Step 1: Replace resampler tests with all-layer tests**

Replace `cosmos_predict2/_src/predict2/models/phys_token_resampler_test.py` with:

```python
import pytest
import torch

from cosmos_predict2._src.predict2.models.phys_token_resampler import PhysTokenResampler


def _small_resampler(num_latents: int = 4) -> PhysTokenResampler:
    return PhysTokenResampler(
        num_latents=num_latents,
        num_layers=2,
        hidden_size=56,
        num_attention_heads=7,
        num_key_value_heads=1,
        layer_mixer_ratio=4,
    )


def test_all_layer_phys_token_resampler_accepts_unbatched_all_layer_states():
    resampler = _small_resampler(num_latents=4)
    decoder_states_all_layers = torch.randn(28, 5, 56, dtype=torch.float32)

    output = resampler(decoder_states_all_layers)

    assert output.shape == (1, 4, 28 * 56)


def test_all_layer_phys_token_resampler_accepts_batched_all_layer_states():
    resampler = _small_resampler(num_latents=3)
    decoder_states_all_layers = torch.randn(2, 28, 6, 56, dtype=torch.float32)

    output = resampler(decoder_states_all_layers)

    assert output.shape == (2, 3, 28 * 56)


def test_all_layer_phys_token_resampler_keeps_output_length_fixed_for_variable_t_len():
    resampler = _small_resampler(num_latents=4)
    short_states = torch.randn(1, 28, 3, 56, dtype=torch.float32)
    long_states = torch.randn(1, 28, 9, 56, dtype=torch.float32)

    short_output = resampler(short_states)
    long_output = resampler(long_states)

    assert short_output.shape == (1, 4, 28 * 56)
    assert long_output.shape == (1, 4, 28 * 56)


def test_all_layer_phys_token_resampler_rejects_wrong_layer_count():
    resampler = _small_resampler(num_latents=4)
    decoder_states_all_layers = torch.randn(27, 5, 56, dtype=torch.float32)

    with pytest.raises(RuntimeError, match="expected 28 decoder layers"):
        resampler(decoder_states_all_layers)


def test_all_layer_phys_token_resampler_rejects_wrong_hidden_size():
    resampler = _small_resampler(num_latents=4)
    decoder_states_all_layers = torch.randn(28, 5, 57, dtype=torch.float32)

    with pytest.raises(RuntimeError, match="expected hidden size 56"):
        resampler(decoder_states_all_layers)


def test_all_layer_phys_token_resampler_layer_mixer_second_linear_is_zero_initialized():
    resampler = _small_resampler(num_latents=4)

    for block in resampler.layers:
        second_linear = block.layer_mixer.net[-1]
        assert torch.count_nonzero(second_linear.weight) == 0
        assert torch.count_nonzero(second_linear.bias) == 0


def test_phys_tokens_append_to_reason1_context_raw_cross_attn_dim():
    reason1_crossattn_emb = torch.randn(1, 512, 100352)
    phys_tokens = torch.zeros(1, 64, 100352)

    crossattn_emb = torch.cat([reason1_crossattn_emb, phys_tokens], dim=1)

    assert crossattn_emb.shape == (1, 576, 100352)
    assert torch.equal(crossattn_emb[:, :512], reason1_crossattn_emb)
    assert torch.count_nonzero(crossattn_emb[:, 512:]) == 0
```

- [ ] **Step 2: Run resampler tests and verify they fail**

Run:

```bash
python -m pytest cosmos_predict2/_src/predict2/models/phys_token_resampler_test.py -q
```

Expected: FAIL because the current `PhysTokenResampler` constructor still expects legacy fields such as `input_dim`, `d_model`, and `output_dim`.

- [ ] **Step 3: Replace the resampler implementation**

Replace `cosmos_predict2/_src/predict2/models/phys_token_resampler.py` with:

```python
# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import torch
import torch.nn.functional as F
from torch import nn


NUM_PHYS_DECODER_LAYERS = 28


class PhysTokenRMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        normed = x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return normed * self.weight


class GQATemporalCrossAttention(nn.Module):
    def __init__(self, hidden_size: int, num_attention_heads: int, num_key_value_heads: int) -> None:
        super().__init__()
        if hidden_size % num_attention_heads != 0:
            raise ValueError(
                f"hidden_size={hidden_size} must be divisible by num_attention_heads={num_attention_heads}"
            )
        if num_attention_heads % num_key_value_heads != 0:
            raise ValueError(
                "num_attention_heads must be divisible by num_key_value_heads, got "
                f"{num_attention_heads} and {num_key_value_heads}"
            )
        self.hidden_size = hidden_size
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads
        self.num_key_value_groups = num_attention_heads // num_key_value_heads
        self.head_dim = hidden_size // num_attention_heads

        kv_dim = num_key_value_heads * self.head_dim
        self.q_norm = PhysTokenRMSNorm(hidden_size)
        self.k_norm = PhysTokenRMSNorm(hidden_size)
        self.q_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.k_proj = nn.Linear(hidden_size, kv_dim, bias=False)
        self.v_proj = nn.Linear(hidden_size, kv_dim, bias=False)
        self.o_proj = nn.Linear(hidden_size, hidden_size, bias=False)

    def forward(self, query: torch.Tensor, key_value: torch.Tensor) -> torch.Tensor:
        batch_size, query_len, _ = query.shape
        _, key_value_len, _ = key_value.shape

        q = self.q_proj(self.q_norm(query))
        k = self.k_proj(self.k_norm(key_value))
        v = self.v_proj(key_value)

        q = q.view(batch_size, query_len, self.num_attention_heads, self.head_dim).transpose(1, 2)
        k = k.view(batch_size, key_value_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)
        v = v.view(batch_size, key_value_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)

        if self.num_key_value_groups > 1:
            k = k.repeat_interleave(self.num_key_value_groups, dim=1)
            v = v.repeat_interleave(self.num_key_value_groups, dim=1)

        attended = F.scaled_dot_product_attention(q, k, v)
        attended = attended.transpose(1, 2).contiguous().view(batch_size, query_len, self.hidden_size)
        return self.o_proj(attended)


class LayerMixer(nn.Module):
    def __init__(self, layer_mixer_ratio: int) -> None:
        super().__init__()
        hidden_layers = NUM_PHYS_DECODER_LAYERS * layer_mixer_ratio
        self.norm = PhysTokenRMSNorm(NUM_PHYS_DECODER_LAYERS)
        self.net = nn.Sequential(
            nn.Linear(NUM_PHYS_DECODER_LAYERS, hidden_layers),
            nn.GELU(),
            nn.Linear(hidden_layers, NUM_PHYS_DECODER_LAYERS),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mixed = x.permute(0, 2, 3, 1)
        mixed = mixed + self.net(self.norm(mixed))
        return mixed.permute(0, 3, 1, 2).contiguous()


class PhysTokenResamplerBlock(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        num_attention_heads: int,
        num_key_value_heads: int,
        layer_mixer_ratio: int,
    ) -> None:
        super().__init__()
        self.cross_attn = GQATemporalCrossAttention(
            hidden_size=hidden_size,
            num_attention_heads=num_attention_heads,
            num_key_value_heads=num_key_value_heads,
        )
        self.layer_mixer = LayerMixer(layer_mixer_ratio=layer_mixer_ratio)

    def forward(self, latents: torch.Tensor, inputs: torch.Tensor) -> torch.Tensor:
        batch_size, num_layers, num_latents, hidden_size = latents.shape
        _, _, token_len, _ = inputs.shape

        query = latents.reshape(batch_size * num_layers, num_latents, hidden_size)
        key_value = inputs.reshape(batch_size * num_layers, token_len, hidden_size)
        attended = self.cross_attn(query, key_value)
        attended = attended.view(batch_size, num_layers, num_latents, hidden_size)

        latents = latents + attended
        return self.layer_mixer(latents)


class PhysTokenResampler(nn.Module):
    expects_all_layer_states = True

    def __init__(
        self,
        num_latents: int = 64,
        num_layers: int = 2,
        hidden_size: int = 3584,
        num_attention_heads: int = 28,
        num_key_value_heads: int = 4,
        layer_mixer_ratio: int = 4,
    ) -> None:
        super().__init__()
        self.num_latents = num_latents
        self.hidden_size = hidden_size
        self.output_dim = NUM_PHYS_DECODER_LAYERS * hidden_size
        self.latent_queries = nn.Parameter(
            torch.randn(NUM_PHYS_DECODER_LAYERS, num_latents, hidden_size) * 0.02
        )
        self.layers = nn.ModuleList(
            [
                PhysTokenResamplerBlock(
                    hidden_size=hidden_size,
                    num_attention_heads=num_attention_heads,
                    num_key_value_heads=num_key_value_heads,
                    layer_mixer_ratio=layer_mixer_ratio,
                )
                for _ in range(num_layers)
            ]
        )

    def _normalize_inputs(self, decoder_states_all_layers: torch.Tensor) -> torch.Tensor:
        if decoder_states_all_layers.ndim == 3:
            decoder_states_all_layers = decoder_states_all_layers.unsqueeze(0)
        if decoder_states_all_layers.ndim != 4:
            raise RuntimeError(
                "PhysToken all-layer resampler expects input shape [28, T_len, hidden] "
                "or [B, 28, T_len, hidden], got "
                f"{tuple(decoder_states_all_layers.shape)}"
            )
        if decoder_states_all_layers.shape[1] != NUM_PHYS_DECODER_LAYERS:
            raise RuntimeError(
                f"PhysToken all-layer resampler expected 28 decoder layers, "
                f"got {decoder_states_all_layers.shape[1]}"
            )
        if decoder_states_all_layers.shape[-1] != self.hidden_size:
            raise RuntimeError(
                f"PhysToken all-layer resampler expected hidden size {self.hidden_size}, "
                f"got {decoder_states_all_layers.shape[-1]}"
            )
        return decoder_states_all_layers

    def forward(self, decoder_states_all_layers: torch.Tensor) -> torch.Tensor:
        inputs = self._normalize_inputs(decoder_states_all_layers)
        batch_size = inputs.shape[0]
        latents = self.latent_queries.unsqueeze(0).expand(batch_size, -1, -1, -1)
        for layer in self.layers:
            latents = layer(latents, inputs)
        return latents.permute(0, 2, 1, 3).contiguous().view(batch_size, self.num_latents, self.output_dim)
```

- [ ] **Step 4: Run resampler tests and verify they pass**

Run:

```bash
python -m pytest cosmos_predict2/_src/predict2/models/phys_token_resampler_test.py -q
```

Expected: PASS.

- [ ] **Step 5: Commit resampler changes**

```bash
git add cosmos_predict2/_src/predict2/models/phys_token_resampler.py \
  cosmos_predict2/_src/predict2/models/phys_token_resampler_test.py
git commit -m "feat: add all-layer PhysToken resampler"
```

## Task 3: Route All-Layer States Through the Model

**Files:**
- Modify: `cosmos_predict2/_src/predict2/models/text2world_model_rectified_flow.py`
- Test: `cosmos_predict2/_src/predict2/models/text2world_model_rectified_flow_phys_token_test.py`

- [ ] **Step 1: Update injection tests to use all-layer states**

In `cosmos_predict2/_src/predict2/models/text2world_model_rectified_flow_phys_token_test.py`, add `import pytest` and replace the fake resampler and tests with:

```python
class ZeroPhysTokenResampler(nn.Module):
    expects_all_layer_states = True

    def __init__(self, num_latents: int, output_dim: int):
        super().__init__()
        self.num_latents = num_latents
        self.output_dim = output_dim
        self.probe = nn.Parameter(torch.empty((), dtype=torch.float32))

    def forward(self, decoder_states: torch.Tensor) -> torch.Tensor:  # noqa: ARG002
        batch_size = 1 if decoder_states.ndim == 3 else decoder_states.shape[0]
        return torch.zeros(
            batch_size,
            self.num_latents,
            self.output_dim,
            device=decoder_states.device,
            dtype=decoder_states.dtype,
        )


def _build_model(use_phys_token: bool = True) -> Text2WorldModelRectifiedFlow:
    model = Text2WorldModelRectifiedFlow.__new__(Text2WorldModelRectifiedFlow)
    nn.Module.__init__(model)
    model.config = SimpleNamespace(use_phys_token=use_phys_token)
    model.phys_token_resampler = ZeroPhysTokenResampler(num_latents=64, output_dim=100352)
    return model
```

Then update the data batches in the existing tests:

```python
data_batch = {"phys_decoder_states_all_layers": torch.randn(28, 13, 3584)}
```

Add this test:

```python
def test_compute_phys_tokens_requires_all_layer_states_for_all_layer_resampler():
    model = _build_model()
    condition = Text2WorldCondition(crossattn_emb=torch.randn(1, 512, 100352), data_type=DataType.VIDEO)
    data_batch = {"phys_decoder_states": torch.randn(13, 3584)}

    with pytest.raises(RuntimeError, match="requires phys_decoder_states_all_layers"):
        model.inject_phys_tokens(condition, data_batch)
```

- [ ] **Step 2: Run model PhysToken tests and verify they fail**

Run:

```bash
python -m pytest cosmos_predict2/_src/predict2/models/text2world_model_rectified_flow_phys_token_test.py -q
```

Expected: FAIL because `_compute_phys_tokens` still looks for `phys_decoder_states`.

- [ ] **Step 3: Update resampler instantiation and all-layer field selection**

In `cosmos_predict2/_src/predict2/models/text2world_model_rectified_flow.py`, replace `add_phys_token_resampler` with:

```python
    def add_phys_token_resampler(self, device: str):
        """Attach the trainable PhysToken resampler to the wrapper model.

        The resampler is invoked before the FSDP-wrapped DiT root forward, so it must not be a
        child of ``self.net``; otherwise FSDP turns its parameters into DTensors while its inputs
        are still regular tensors.
        """
        if not getattr(self.config, "use_phys_token", False):
            return
        phys_config = self.config.phys_token_config
        self.phys_token_resampler = PhysTokenResampler(
            num_latents=phys_config.num_latents,
            num_layers=phys_config.num_layers,
            hidden_size=phys_config.hidden_size,
            num_attention_heads=phys_config.num_attention_heads,
            num_key_value_heads=phys_config.num_key_value_heads,
            layer_mixer_ratio=phys_config.layer_mixer_ratio,
        ).to(device=device, dtype=self.tensor_kwargs["dtype"])
```

In the same file, replace `_compute_phys_tokens` with:

```python
    def _compute_phys_tokens(self, condition, data_batch: dict[str, torch.Tensor]) -> torch.Tensor | None:
        if not getattr(self.config, "use_phys_token", False):
            return None
        if not hasattr(self, "phys_token_resampler"):
            return None

        expects_all_layer_states = getattr(self.phys_token_resampler, "expects_all_layer_states", False)
        if expects_all_layer_states:
            if "phys_decoder_states_all_layers" not in data_batch:
                raise RuntimeError(
                    "PhysToken all-layer resampler requires phys_decoder_states_all_layers in data_batch."
                )
            phys_decoder_states = data_batch["phys_decoder_states_all_layers"]
        else:
            if "phys_decoder_states" not in data_batch:
                return None
            phys_decoder_states = data_batch["phys_decoder_states"]

        try:
            resampler_dtype = next(self.phys_token_resampler.parameters()).dtype
        except StopIteration:
            resampler_dtype = condition.crossattn_emb.dtype

        phys_decoder_states = phys_decoder_states.to(
            device=condition.crossattn_emb.device,
            dtype=resampler_dtype,
        )
        return self.phys_token_resampler(phys_decoder_states).to(dtype=condition.crossattn_emb.dtype)
```

- [ ] **Step 4: Run model PhysToken tests and verify they pass**

Run:

```bash
python -m pytest cosmos_predict2/_src/predict2/models/text2world_model_rectified_flow_phys_token_test.py -q
```

Expected: PASS.

- [ ] **Step 5: Commit model routing changes**

```bash
git add cosmos_predict2/_src/predict2/models/text2world_model_rectified_flow.py \
  cosmos_predict2/_src/predict2/models/text2world_model_rectified_flow_phys_token_test.py
git commit -m "feat: route all-layer PhysToken states"
```

## Task 4: Update GR1 PhysToken Experiment Config

**Files:**
- Modify: `cosmos_predict2/experiments/base/groot_lora.py`
- Test: `cosmos_predict2/experiments/base/groot_lora_test.py`

- [ ] **Step 1: Update the config test expectations**

In `cosmos_predict2/experiments/base/groot_lora_test.py`, replace the PhysToken config assertions with:

```python
    assert model_config.phys_token_config.num_latents == 64
    assert model_config.phys_token_config.num_layers == 2
    assert model_config.phys_token_config.hidden_size == 3584
    assert model_config.phys_token_config.num_attention_heads == 28
    assert model_config.phys_token_config.num_key_value_heads == 4
    assert model_config.phys_token_config.layer_mixer_ratio == 4
```

- [ ] **Step 2: Run the config test and verify it fails**

Run:

```bash
python -m pytest cosmos_predict2/experiments/base/groot_lora_test.py::test_predict2_lora_training_2b_groot_gr1_480_phys_token_config -q
```

Expected: FAIL because the config still exposes legacy fields such as `input_dim`, `d_model`, and `output_dim`.

- [ ] **Step 3: Update the PhysToken config**

In `cosmos_predict2/experiments/base/groot_lora.py`, replace the `phys_token_config=dict(...)` block in `_lora_model_phys_token` with:

```python
        phys_token_config=dict(
            num_latents=64,
            num_layers=2,
            hidden_size=3584,
            num_attention_heads=28,
            num_key_value_heads=4,
            layer_mixer_ratio=4,
        ),
```

- [ ] **Step 4: Run the config test and verify it passes**

Run:

```bash
python -m pytest cosmos_predict2/experiments/base/groot_lora_test.py::test_predict2_lora_training_2b_groot_gr1_480_phys_token_config -q
```

Expected: PASS.

- [ ] **Step 5: Commit config changes**

```bash
git add cosmos_predict2/experiments/base/groot_lora.py cosmos_predict2/experiments/base/groot_lora_test.py
git commit -m "config: use all-layer PhysToken resampler"
```

## Task 5: End-to-End Verification

**Files:**
- Verify: all files changed in Tasks 1-4

- [ ] **Step 1: Run focused PhysToken tests**

Run:

```bash
python -m pytest \
  cosmos_predict2/_src/predict2/datasets/local_datasets/dataset_video_phys_cache_test.py \
  cosmos_predict2/_src/predict2/models/phys_token_resampler_test.py \
  cosmos_predict2/_src/predict2/models/text2world_model_rectified_flow_phys_token_test.py \
  cosmos_predict2/experiments/base/groot_lora_test.py::test_predict2_lora_training_2b_groot_gr1_480_phys_token_config \
  -q
```

Expected: PASS.

- [ ] **Step 2: Run cache extraction tests**

Run:

```bash
python -m pytest scripts/cache_phys_tokens_test.py -q
```

Expected: PASS, confirming the offline cache still writes all-layer decoder states with final-layer compatibility.

- [ ] **Step 3: Check formatting-sensitive diff issues**

Run:

```bash
git diff --check
```

Expected: no whitespace errors.

- [ ] **Step 4: Review changed file list**

Run:

```bash
git status --short
```

Expected: only intended implementation files are modified, plus any pre-existing unrelated worktree changes that were present before this plan execution.

- [ ] **Step 5: Commit verification-only cleanup if needed**

If Step 3 or Step 4 required small cleanup edits, commit those edits:

```bash
git add cosmos_predict2/_src/predict2/datasets/local_datasets/dataset_video.py \
  cosmos_predict2/_src/predict2/datasets/local_datasets/dataset_video_phys_cache_test.py \
  cosmos_predict2/_src/predict2/models/phys_token_resampler.py \
  cosmos_predict2/_src/predict2/models/phys_token_resampler_test.py \
  cosmos_predict2/_src/predict2/models/text2world_model_rectified_flow.py \
  cosmos_predict2/_src/predict2/models/text2world_model_rectified_flow_phys_token_test.py \
  cosmos_predict2/experiments/base/groot_lora.py \
  cosmos_predict2/experiments/base/groot_lora_test.py
git commit -m "test: verify all-layer PhysToken resampler"
```

Expected: no commit is needed if all earlier task commits already contain the complete changes and verification passes without cleanup.

## Self-Review

- Spec coverage: Task 1 covers all-layer cache exposure; Task 2 covers shared 2-block GQA temporal cross-attention, residual layer mixer, fixed output length, shape validation, and zero-init mixer; Task 3 covers all-layer model routing and raw-space injection; Task 4 covers the public config surface; Task 5 covers focused verification.
- Placeholder scan: the plan contains no placeholder fields or deferred implementation instructions.
- Type consistency: plan uses `phys_decoder_states_all_layers` for all-layer inputs, `phys_decoder_states` only for legacy final-layer compatibility, `PhysTokenResampler` as the existing imported class name, and `[B, 64, 100352]` as the output contract.

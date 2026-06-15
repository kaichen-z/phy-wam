# PhysToken-Only Training Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a GR1 PhysToken-only training path that freezes Cosmos, trains only the PhysToken Resampler Branch, keeps Reason1 full-layer raw-space injection, and starts the branch with a ControlNet-inspired zero-start connector.

**Architecture:** Implement an explicit `train_only_phys_token` mode in `Text2WorldModelRectifiedFlow`. The mode rejects LoRA/DoRA, freezes `self.net`, leaves only `phys_token_resampler.*` trainable, saves/loads the branch through wrapper-level checkpoints, and uses a zero-start resampler option for the new independent experiment.

**Tech Stack:** Python, PyTorch, attrs configs, Hydra config store, pytest, Docker image built from `docker/gr1-lora.Dockerfile`.

---

## Hard Constraints

- The text-conditioning path must remain Cosmos Reason1 full-layer raw cross-attention context. Do not fall back to 1024-wide T5 embeddings or post-`crossattn_proj` append. The PhysToken raw-space shape remains `[B, 64, 100352]`, where `100352 = 28 * 3584`.
- All implementation validation, including pytest, must run inside a container built from `/nvme3/zeyang/projects/cosmos-predict2.5/docker/gr1-lora.Dockerfile`.
- Do not stage or commit unrelated local changes. The working tree currently has unrelated edits outside this plan.

## Container Command Template

Run this once before executing task commands:

```bash
cd /nvme3/zeyang/projects/cosmos-predict2.5
docker build -f docker/gr1-lora.Dockerfile -t cosmos-gr1-lora:phystoken-only .
docker run -d --name cosmos-gr1-lora-phystoken --gpus all --ipc=host \
  --ulimit memlock=-1 --ulimit stack=67108864 --network=host \
  -v /nvme3/zeyang/projects/cosmos-predict2.5:/workspace \
  -w /workspace \
  cosmos-gr1-lora:phystoken-only sleep infinity
```

Every verification command below is already expanded as a `docker exec` invocation against `cosmos-gr1-lora-phystoken`.

## File Structure

- `cosmos_predict2/_src/predict2/models/phys_token_resampler.py`: add the zero-start resampler option without changing default behavior for historical joint-training experiments.
- `cosmos_predict2/_src/predict2/models/phys_token_resampler_test.py`: cover zero-start output and preserve Reason1 full-layer raw-space shape.
- `cosmos_predict2/_src/predict2/models/text2world_model_rectified_flow.py`: add `train_only_phys_token`, freeze/validate trainable boundaries, fix gradient clipping, and save/load `phys_token_resampler.*`.
- `cosmos_predict2/_src/predict2/models/text2world_model_rectified_flow_train_boundary_test.py`: test config rejection, freeze boundary, optimizer visibility, and gradient clipping.
- `cosmos_predict2/_src/predict2/models/text2world_model_rectified_flow_checkpoint_test.py`: test state dict and checkpoint load behavior for `phys_token_resampler.*`.
- `cosmos_predict2/experiments/base/groot_lora.py`: register the new independent PhysToken-only GR1 experiment.
- `cosmos_predict2/experiments/base/groot_lora_test.py`: test the new Hydra experiment config and keep old joint LoRA config intact.
- `cosmos_predict2/_src/predict2/utils/optim_instantiate_test.py`: add a regression that frozen base params are excluded when only the wrapper PhysToken branch is trainable.
- `docs/post-training_video2world_gr00t_lora.md`: document the new recommended PhysToken-only command and label the old PhysToken LoRA route as a joint-training baseline.

---

### Task 1: Add Zero-Start PhysToken Resampler Option

**Files:**
- Modify: `cosmos_predict2/_src/predict2/models/phys_token_resampler.py`
- Modify: `cosmos_predict2/_src/predict2/models/phys_token_resampler_test.py`

- [ ] **Step 1: Write the failing resampler tests**

In `cosmos_predict2/_src/predict2/models/phys_token_resampler_test.py`, replace `_small_resampler` with:

```python
def _small_resampler(num_latents: int = 4, zero_init_output: bool = False) -> PhysTokenResampler:
    return PhysTokenResampler(
        num_latents=num_latents,
        num_layers=2,
        hidden_size=56,
        num_attention_heads=7,
        num_key_value_heads=1,
        layer_mixer_ratio=4,
        zero_init_output=zero_init_output,
    )
```

Add these tests at the end of the file:

```python
def test_all_layer_phys_token_resampler_zero_init_output_starts_at_zero():
    resampler = _small_resampler(num_latents=4, zero_init_output=True)
    decoder_states_all_layers = torch.randn(2, 28, 6, 56, dtype=torch.float32)

    output = resampler(decoder_states_all_layers)

    assert output.shape == (2, 4, 28 * 56)
    assert torch.count_nonzero(output) == 0
    assert torch.count_nonzero(resampler.latent_queries) == 0
    for block in resampler.layers:
        assert torch.count_nonzero(block.cross_attn.o_proj.weight) == 0


def test_phys_tokens_raw_space_matches_cosmos_reason1_full_layer_width():
    qwen_decoder_layers = 28
    qwen_hidden_size = 3584
    reason1_full_layer_width = qwen_decoder_layers * qwen_hidden_size

    reason1_crossattn_emb = torch.randn(1, 512, reason1_full_layer_width)
    phys_tokens = torch.zeros(1, 64, reason1_full_layer_width)
    crossattn_emb = torch.cat([reason1_crossattn_emb, phys_tokens], dim=1)

    assert reason1_full_layer_width == 100352
    assert crossattn_emb.shape == (1, 576, 100352)
```

- [ ] **Step 2: Run the test to verify it fails**

Run:

```bash
docker exec -e HF_HOME=/workspace/.cache/huggingface \
  -e HF_ENDPOINT=https://hf-mirror.com \
  -e HF_HUB_DISABLE_XET=1 \
  -e IMAGINAIRE_OUTPUT_ROOT=/workspace/outputs/imaginaire \
  cosmos-gr1-lora-phystoken bash -lc 'cd /workspace && pytest cosmos_predict2/_src/predict2/models/phys_token_resampler_test.py -v'
```

Expected: FAIL with `TypeError: PhysTokenResampler.__init__() got an unexpected keyword argument 'zero_init_output'`.

- [ ] **Step 3: Implement zero-start initialization**

In `cosmos_predict2/_src/predict2/models/phys_token_resampler.py`, update the `PhysTokenResampler.__init__` signature:

```python
    def __init__(
        self,
        num_latents: int = 64,
        num_layers: int = 2,
        hidden_size: int = 3584,
        num_attention_heads: int = 28,
        num_key_value_heads: int = 4,
        layer_mixer_ratio: int = 4,
        zero_init_output: bool = False,
    ) -> None:
```

After the assignment that creates `self.layers` and before `_normalize_inputs`, add:

```python
        if zero_init_output:
            self._zero_init_output()
```

Add this method to `PhysTokenResampler` before `_normalize_inputs`:

```python
    def _zero_init_output(self) -> None:
        nn.init.zeros_(self.latent_queries)
        for layer in self.layers:
            nn.init.zeros_(layer.cross_attn.o_proj.weight)
```

This avoids a dense `[100352, 100352]` final projection and avoids a learnable injection gate. It uses the ControlNet-style zero connector idea by zeroing the trainable connector from branch features to emitted PhysTokens while keeping the existing output shape.

- [ ] **Step 4: Run the resampler tests**

Run:

```bash
docker exec -e HF_HOME=/workspace/.cache/huggingface \
  -e HF_ENDPOINT=https://hf-mirror.com \
  -e HF_HUB_DISABLE_XET=1 \
  -e IMAGINAIRE_OUTPUT_ROOT=/workspace/outputs/imaginaire \
  cosmos-gr1-lora-phystoken bash -lc 'cd /workspace && pytest cosmos_predict2/_src/predict2/models/phys_token_resampler_test.py -v'
```

Expected: PASS.

- [ ] **Step 5: Commit Task 1**

```bash
git add cosmos_predict2/_src/predict2/models/phys_token_resampler.py cosmos_predict2/_src/predict2/models/phys_token_resampler_test.py
git commit -m "feat: add zero-start phys token resampler"
```

---

### Task 2: Add Explicit PhysToken-Only Trainable Boundary

**Files:**
- Modify: `cosmos_predict2/_src/predict2/models/text2world_model_rectified_flow.py`
- Create: `cosmos_predict2/_src/predict2/models/text2world_model_rectified_flow_train_boundary_test.py`

- [ ] **Step 1: Write the failing train-boundary tests**

Create `cosmos_predict2/_src/predict2/models/text2world_model_rectified_flow_train_boundary_test.py`:

```python
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from cosmos_predict2._src.predict2.models.text2world_model_rectified_flow import Text2WorldModelRectifiedFlow
from cosmos_predict2._src.predict2.utils.optim_instantiate import get_base_optimizer


def _build_model(
    *,
    train_only_phys_token: bool = True,
    use_phys_token: bool = True,
    use_lora: bool = False,
    use_dora: bool = False,
) -> Text2WorldModelRectifiedFlow:
    model = Text2WorldModelRectifiedFlow.__new__(Text2WorldModelRectifiedFlow)
    nn.Module.__init__(model)
    model.config = SimpleNamespace(
        train_only_phys_token=train_only_phys_token,
        use_phys_token=use_phys_token,
        use_lora=use_lora,
        use_dora=use_dora,
    )
    model.net = nn.Linear(4, 4)
    model.phys_token_resampler = nn.Linear(4, 4)
    return model


def test_train_only_phys_token_rejects_disabled_phys_token():
    model = _build_model(use_phys_token=False)

    with pytest.raises(ValueError, match="requires use_phys_token=True"):
        model._validate_phys_token_only_config()


def test_train_only_phys_token_rejects_lora_or_dora():
    lora_model = _build_model(use_lora=True)
    dora_model = _build_model(use_dora=True)

    with pytest.raises(ValueError, match="does not create LoRA or DoRA"):
        lora_model._validate_phys_token_only_config()
    with pytest.raises(ValueError, match="does not create LoRA or DoRA"):
        dora_model._validate_phys_token_only_config()


def test_apply_phys_token_only_training_boundary_freezes_net_and_keeps_resampler_trainable():
    model = _build_model()

    model._apply_phys_token_only_training_boundary()

    assert all(not param.requires_grad for param in model.net.parameters())
    assert all(param.requires_grad for param in model.phys_token_resampler.parameters())
    assert [name for name, param in model.named_parameters() if param.requires_grad] == [
        "phys_token_resampler.weight",
        "phys_token_resampler.bias",
    ]


def test_train_only_phys_token_assertion_rejects_non_resampler_trainable_parameters():
    model = _build_model()
    model.phys_token_resampler.requires_grad_(False)

    with pytest.raises(RuntimeError, match="net.weight"):
        model._assert_only_phys_token_trainable()


def test_phys_token_only_optimizer_sees_only_resampler_parameters_after_boundary():
    model = _build_model()
    model._apply_phys_token_only_training_boundary()

    optimizer = get_base_optimizer(model, lr=1e-3, weight_decay=0.01)

    assert len(optimizer.param_groups) == 1
    assert [id(param) for param in optimizer.param_groups[0]["params"]] == [
        id(param) for param in model.phys_token_resampler.parameters()
    ]


def test_clip_grad_norm_includes_phys_token_resampler_when_train_only():
    model = _build_model()
    model._apply_phys_token_only_training_boundary()
    for param in model.phys_token_resampler.parameters():
        param.grad = torch.ones_like(param)

    total_norm = model.clip_grad_norm_(max_norm=0.1)

    assert total_norm > 0
    clipped_norm = torch.linalg.vector_norm(
        torch.stack([param.grad.norm() for param in model.phys_token_resampler.parameters()])
    )
    assert float(clipped_norm) <= 0.10001
```

- [ ] **Step 2: Run the tests to verify they fail**

Run:

```bash
docker exec -e HF_HOME=/workspace/.cache/huggingface \
  -e HF_ENDPOINT=https://hf-mirror.com \
  -e HF_HUB_DISABLE_XET=1 \
  -e IMAGINAIRE_OUTPUT_ROOT=/workspace/outputs/imaginaire \
  cosmos-gr1-lora-phystoken bash -lc 'cd /workspace && pytest cosmos_predict2/_src/predict2/models/text2world_model_rectified_flow_train_boundary_test.py -v'
```

Expected: FAIL with `AttributeError` for `_validate_phys_token_only_config`.

- [ ] **Step 3: Add the config field**

In `Text2WorldModelRectifiedFlowConfig`, after `phys_token_config: Optional[Any] = None`, add:

```python
    train_only_phys_token: bool = False
```

- [ ] **Step 4: Add validation and boundary helpers**

In `Text2WorldModelRectifiedFlow.__init__`, after `self.config = config`, add:

```python
        self._validate_phys_token_only_config()
```

After `setup_data_key`, add:

```python
    def _validate_phys_token_only_config(self) -> None:
        if not getattr(self.config, "train_only_phys_token", False):
            return
        if not getattr(self.config, "use_phys_token", False):
            raise ValueError("train_only_phys_token=True requires use_phys_token=True.")
        if getattr(self.config, "use_lora", False) or getattr(self.config, "use_dora", False):
            raise ValueError("PhysToken-only training does not create LoRA or DoRA adapters.")

    def _assert_only_phys_token_trainable(self) -> None:
        if not getattr(self.config, "train_only_phys_token", False):
            return
        invalid_names = [
            name
            for name, param in self.named_parameters()
            if param.requires_grad and not name.startswith("phys_token_resampler.")
        ]
        if invalid_names:
            raise RuntimeError(
                "PhysToken-only training expected only phys_token_resampler.* trainable parameters, "
                f"but found: {invalid_names}"
            )

    def _apply_phys_token_only_training_boundary(self) -> None:
        if not getattr(self.config, "train_only_phys_token", False):
            return
        if not hasattr(self, "phys_token_resampler"):
            raise RuntimeError("train_only_phys_token=True requires an initialized phys_token_resampler.")
        self.net.requires_grad_(False)
        self.phys_token_resampler.requires_grad_(True)
        self._assert_only_phys_token_trainable()
```

- [ ] **Step 5: Apply the boundary after resampler creation**

In `set_up_model`, replace:

```python
            self.add_phys_token_resampler(device="cuda")
            self._param_count = count_params(self.net, verbose=False)
```

with:

```python
            self.add_phys_token_resampler(device="cuda")
            self._apply_phys_token_only_training_boundary()
            self._param_count = count_params(self.net, verbose=False)
```

- [ ] **Step 6: Assert the boundary before optimizer construction**

In `init_optimizer_scheduler`, before `optimizer = lazy_instantiate(optimizer_config, model=self)`, add:

```python
        self._assert_only_phys_token_trainable()
```

- [ ] **Step 7: Include the wrapper PhysToken branch in gradient clipping**

Replace `clip_grad_norm_` with:

```python
    def clip_grad_norm_(
        self,
        max_norm: float,
        norm_type: float = 2.0,
        error_if_nonfinite: bool = False,
        foreach: Optional[bool] = None,
    ):
        if getattr(self.config, "train_only_phys_token", False):
            parameters = [param for param in self.parameters() if param.requires_grad]
        else:
            parameters = self.net.parameters()
        return clip_grad_norm_(
            parameters,
            max_norm,
            norm_type=norm_type,
            error_if_nonfinite=error_if_nonfinite,
            foreach=foreach,
        )
```

- [ ] **Step 8: Run the train-boundary tests**

Run:

```bash
docker exec -e HF_HOME=/workspace/.cache/huggingface \
  -e HF_ENDPOINT=https://hf-mirror.com \
  -e HF_HUB_DISABLE_XET=1 \
  -e IMAGINAIRE_OUTPUT_ROOT=/workspace/outputs/imaginaire \
  cosmos-gr1-lora-phystoken bash -lc 'cd /workspace && pytest cosmos_predict2/_src/predict2/models/text2world_model_rectified_flow_train_boundary_test.py -v'
```

Expected: PASS.

- [ ] **Step 9: Commit Task 2**

```bash
git add cosmos_predict2/_src/predict2/models/text2world_model_rectified_flow.py cosmos_predict2/_src/predict2/models/text2world_model_rectified_flow_train_boundary_test.py
git commit -m "feat: enforce phystoken-only trainable boundary"
```

---

### Task 3: Save and Load PhysToken Branch Checkpoints

**Files:**
- Modify: `cosmos_predict2/_src/predict2/models/text2world_model_rectified_flow.py`
- Create: `cosmos_predict2/_src/predict2/models/text2world_model_rectified_flow_checkpoint_test.py`

- [ ] **Step 1: Write the failing checkpoint tests**

Create `cosmos_predict2/_src/predict2/models/text2world_model_rectified_flow_checkpoint_test.py`:

```python
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from cosmos_predict2._src.predict2.models.text2world_model_rectified_flow import Text2WorldModelRectifiedFlow


def _build_model(*, train_only_phys_token: bool = True) -> Text2WorldModelRectifiedFlow:
    model = Text2WorldModelRectifiedFlow.__new__(Text2WorldModelRectifiedFlow)
    nn.Module.__init__(model)
    model.config = SimpleNamespace(
        train_only_phys_token=train_only_phys_token,
        ema=SimpleNamespace(enabled=False),
    )
    model.net = nn.Linear(4, 4)
    model.phys_token_resampler = nn.Linear(4, 4)
    return model


def test_state_dict_includes_phys_token_resampler_keys():
    model = _build_model()

    state = model.state_dict()

    assert "net.weight" in state
    assert "net.bias" in state
    assert "phys_token_resampler.weight" in state
    assert "phys_token_resampler.bias" in state


def test_load_state_dict_allows_base_checkpoint_without_phys_token_keys_for_train_only():
    model = _build_model(train_only_phys_token=True)
    base_state = {
        "net.weight": torch.randn_like(model.net.weight),
        "net.bias": torch.randn_like(model.net.bias),
    }

    result = model.load_state_dict(base_state, strict=True)

    assert result.missing_keys == []
    assert result.unexpected_keys == []


def test_load_state_dict_rejects_missing_non_phys_token_keys():
    model = _build_model(train_only_phys_token=True)
    broken_state = {
        "net.weight": torch.randn_like(model.net.weight),
    }

    with pytest.raises(RuntimeError, match="Missing key"):
        model.load_state_dict(broken_state, strict=True)


def test_load_state_dict_restores_phys_token_resampler_when_keys_are_present():
    model = _build_model(train_only_phys_token=True)
    state = {
        "net.weight": torch.randn_like(model.net.weight),
        "net.bias": torch.randn_like(model.net.bias),
        "phys_token_resampler.weight": torch.full_like(model.phys_token_resampler.weight, 3.0),
        "phys_token_resampler.bias": torch.full_like(model.phys_token_resampler.bias, 4.0),
    }

    result = model.load_state_dict(state, strict=True)

    assert result.missing_keys == []
    assert result.unexpected_keys == []
    assert torch.equal(model.phys_token_resampler.weight, state["phys_token_resampler.weight"])
    assert torch.equal(model.phys_token_resampler.bias, state["phys_token_resampler.bias"])
```

- [ ] **Step 2: Run the checkpoint tests to verify they fail**

Run:

```bash
docker exec -e HF_HOME=/workspace/.cache/huggingface \
  -e HF_ENDPOINT=https://hf-mirror.com \
  -e HF_HUB_DISABLE_XET=1 \
  -e IMAGINAIRE_OUTPUT_ROOT=/workspace/outputs/imaginaire \
  cosmos-gr1-lora-phystoken bash -lc 'cd /workspace && pytest cosmos_predict2/_src/predict2/models/text2world_model_rectified_flow_checkpoint_test.py -v'
```

Expected: FAIL because `state_dict()` does not include `phys_token_resampler.*`.

- [ ] **Step 3: Include the wrapper resampler in `state_dict()`**

Replace `state_dict` in `Text2WorldModelRectifiedFlow` with:

```python
    def state_dict(self) -> Dict[str, Any]:  # noqa: F821
        net_state_dict = self.net.state_dict(prefix="net.")
        if hasattr(self, "phys_token_resampler"):
            net_state_dict.update(self.phys_token_resampler.state_dict(prefix="phys_token_resampler."))
        if self.config.ema.enabled:
            ema_state_dict = self.net_ema.state_dict(prefix="net_ema.")
            net_state_dict.update(ema_state_dict)
        return net_state_dict
```

- [ ] **Step 4: Parse PhysToken resampler keys in `load_state_dict()`**

Inside `load_state_dict`, replace the state-dict split loop with:

```python
        _reg_state_dict = collections.OrderedDict()
        _ema_state_dict = collections.OrderedDict()
        _phys_token_state_dict = collections.OrderedDict()
        for k, v in state_dict.items():
            if k.startswith("net."):
                _reg_state_dict[k.replace("net.", "")] = v
            elif k.startswith("net_ema."):
                _ema_state_dict[k.replace("net_ema.", "")] = v
            elif k.startswith("phys_token_resampler."):
                _phys_token_state_dict[k.replace("phys_token_resampler.", "")] = v
```

- [ ] **Step 5: Load PhysToken keys in strict mode**

In the `if strict:` branch, after loading `self.net` and optional EMA, add:

```python
            phys_token_results = _IncompatibleKeys(missing_keys=[], unexpected_keys=[])
            if hasattr(self, "phys_token_resampler"):
                if _phys_token_state_dict:
                    phys_token_results = self.phys_token_resampler.load_state_dict(
                        _phys_token_state_dict, strict=True, assign=assign
                    )
                elif getattr(self.config, "train_only_phys_token", False):
                    log.warning(
                        "No phys_token_resampler.* keys found in checkpoint; "
                        "starting PhysToken Resampler Branch from fresh initialization."
                    )
                else:
                    phys_token_results = self.phys_token_resampler.load_state_dict(
                        _phys_token_state_dict, strict=True, assign=assign
                    )
```

Update the returned `_IncompatibleKeys` to include PhysToken results:

```python
            return _IncompatibleKeys(
                missing_keys=reg_results.missing_keys
                + phys_token_results.missing_keys
                + (ema_results.missing_keys if self.config.ema.enabled else []),
                unexpected_keys=reg_results.unexpected_keys
                + phys_token_results.unexpected_keys
                + (ema_results.unexpected_keys if self.config.ema.enabled else []),
            )
```

- [ ] **Step 6: Load PhysToken keys in non-strict mode**

In the `else:` branch, after optional EMA non-strict loading, add:

```python
            if hasattr(self, "phys_token_resampler"):
                if _phys_token_state_dict:
                    log.critical("load phys_token_resampler in non-strict mode")
                    log.critical(
                        non_strict_load_model(self.phys_token_resampler, _phys_token_state_dict), rank0_only=False
                    )
                else:
                    log.warning(
                        "No phys_token_resampler.* keys found in checkpoint; "
                        "starting PhysToken Resampler Branch from fresh initialization."
                    )
```

- [ ] **Step 7: Run checkpoint tests**

Run:

```bash
docker exec -e HF_HOME=/workspace/.cache/huggingface \
  -e HF_ENDPOINT=https://hf-mirror.com \
  -e HF_HUB_DISABLE_XET=1 \
  -e IMAGINAIRE_OUTPUT_ROOT=/workspace/outputs/imaginaire \
  cosmos-gr1-lora-phystoken bash -lc 'cd /workspace && pytest cosmos_predict2/_src/predict2/models/text2world_model_rectified_flow_checkpoint_test.py -v'
```

Expected: PASS.

- [ ] **Step 8: Commit Task 3**

```bash
git add cosmos_predict2/_src/predict2/models/text2world_model_rectified_flow.py cosmos_predict2/_src/predict2/models/text2world_model_rectified_flow_checkpoint_test.py
git commit -m "feat: checkpoint phys token resampler branch"
```

---

### Task 4: Register the Independent PhysToken-Only GR1 Experiment

**Files:**
- Modify: `cosmos_predict2/experiments/base/groot_lora.py`
- Modify: `cosmos_predict2/experiments/base/groot_lora_test.py`

- [ ] **Step 1: Write the failing experiment config test**

Append this test to `cosmos_predict2/experiments/base/groot_lora_test.py`:

```python
def test_predict2_phystoken_only_training_2b_groot_gr1_480_config():
    config = make_config()
    config = override(config, ["--", "experiment=predict2_phystoken_only_training_2b_groot_gr1_480"])

    assert config.job.project == "cosmos_predict_v2p5"
    assert config.job.group == "phystoken_only"
    assert config.job.name == "2b_groot_gr1_480_phystoken_only"

    assert config.dataloader_train.dataset.dataset_dir == "datasets/benchmark_train/gr1"
    assert config.dataloader_train.dataset.phys_cache_dir == "phys_cache"
    assert config.dataloader_train.dataset.text_embeddings_cache_dir == "reason1_embeddings"
    assert config.dataloader_train.batch_size == 1

    assert config.checkpoint.load_path == MODEL_CHECKPOINTS[ModelKey(post_trained=True)].s3.uri
    assert config.checkpoint.save_iter == 2300

    model_config = config.model.config
    assert model_config.use_lora is False
    assert model_config.use_dora is False
    assert model_config.use_phys_token is True
    assert model_config.train_only_phys_token is True
    assert model_config.text_encoder_config is None
    assert model_config.min_num_conditional_frames == 2
    assert model_config.max_num_conditional_frames == 2
    assert model_config.conditioning_strategy == "frame_replace"
    assert model_config.denoise_replace_gt_frames is True

    assert model_config.phys_token_config.num_latents == 64
    assert model_config.phys_token_config.num_layers == 2
    assert model_config.phys_token_config.hidden_size == 3584
    assert model_config.phys_token_config.num_attention_heads == 28
    assert model_config.phys_token_config.num_key_value_heads == 4
    assert model_config.phys_token_config.layer_mixer_ratio == 4
    assert model_config.phys_token_config.zero_init_output is True
    assert 28 * model_config.phys_token_config.hidden_size == 100352
```

- [ ] **Step 2: Run the experiment test to verify it fails**

Run:

```bash
docker exec -e HF_HOME=/workspace/.cache/huggingface \
  -e HF_ENDPOINT=https://hf-mirror.com \
  -e HF_HUB_DISABLE_XET=1 \
  -e IMAGINAIRE_OUTPUT_ROOT=/workspace/outputs/imaginaire \
  cosmos-gr1-lora-phystoken bash -lc 'cd /workspace && pytest cosmos_predict2/experiments/base/groot_lora_test.py::test_predict2_phystoken_only_training_2b_groot_gr1_480_config -v'
```

Expected: FAIL because Hydra cannot find `predict2_phystoken_only_training_2b_groot_gr1_480`.

- [ ] **Step 3: Add the PhysToken-only model config**

In `cosmos_predict2/experiments/base/groot_lora.py`, after `_lora_model_phys_token`, add:

```python
_phystoken_only_model = dict(
    config=dict(
        use_lora=False,
        use_dora=False,
        min_num_conditional_frames=2,
        max_num_conditional_frames=2,
        conditional_frames_probs=None,
        conditioning_strategy="frame_replace",
        denoise_replace_gt_frames=True,
        text_encoder_config=None,
        use_phys_token=True,
        train_only_phys_token=True,
        phys_token_config=dict(
            num_latents=64,
            num_layers=2,
            hidden_size=3584,
            num_attention_heads=28,
            num_key_value_heads=4,
            layer_mixer_ratio=4,
            zero_init_output=True,
        ),
    ),
)
```

- [ ] **Step 4: Add the new experiment dict**

After `predict2_lora_training_2b_groot_gr1_480_phys_token`, add:

```python
predict2_phystoken_only_training_2b_groot_gr1_480 = dict(
    defaults=_lora_defaults,
    job=dict(
        project="cosmos_predict_v2p5",
        group="phystoken_only",
        name="2b_groot_gr1_480_phystoken_only",
    ),
    dataloader_train=dataloader_train_gr1_lora_phys_token,
    dataloader_val=None,
    checkpoint=_lora_checkpoint,
    optimizer=_lora_optimizer,
    scheduler=_lora_scheduler,
    trainer=_lora_trainer,
    model=_phystoken_only_model,
    model_parallel=_lora_model_parallel,
)
```

- [ ] **Step 5: Register the new experiment**

Add `predict2_phystoken_only_training_2b_groot_gr1_480` to the `for _item in [` list before `predict2_lora_training_2b_groot_gr1_480_phys_token_cached_reason1`.

- [ ] **Step 6: Pass `zero_init_output` into the resampler**

In `Text2WorldModelRectifiedFlow.add_phys_token_resampler`, add the argument:

```python
            zero_init_output=getattr(phys_config, "zero_init_output", False),
```

The full constructor call should remain the same except for this added keyword.

- [ ] **Step 7: Run experiment config tests**

Run:

```bash
docker exec -e HF_HOME=/workspace/.cache/huggingface \
  -e HF_ENDPOINT=https://hf-mirror.com \
  -e HF_HUB_DISABLE_XET=1 \
  -e IMAGINAIRE_OUTPUT_ROOT=/workspace/outputs/imaginaire \
  cosmos-gr1-lora-phystoken bash -lc 'cd /workspace && pytest cosmos_predict2/experiments/base/groot_lora_test.py -v'
```

Expected: PASS.

- [ ] **Step 8: Commit Task 4**

```bash
git add cosmos_predict2/experiments/base/groot_lora.py cosmos_predict2/experiments/base/groot_lora_test.py cosmos_predict2/_src/predict2/models/text2world_model_rectified_flow.py
git commit -m "feat: register gr1 phystoken-only experiment"
```

---

### Task 5: Add Optimizer Regression for Frozen Base Parameters

**Files:**
- Modify: `cosmos_predict2/_src/predict2/utils/optim_instantiate_test.py`

- [ ] **Step 1: Add the optimizer regression test**

Append this test to `cosmos_predict2/_src/predict2/utils/optim_instantiate_test.py`:

```python
def test_optimizer_excludes_frozen_base_when_only_phys_token_is_trainable():
    model = DummyWrapperWithPhysTokenResampler()
    model.net.requires_grad_(False)

    optimizer = get_base_optimizer(model, lr=1e-3, weight_decay=0.01)

    assert len(optimizer.param_groups) == 1
    assert [id(param) for param in optimizer.param_groups[0]["params"]] == [
        id(param) for param in model.phys_token_resampler.parameters()
    ]
```

- [ ] **Step 2: Run optimizer tests**

Run:

```bash
docker exec -e HF_HOME=/workspace/.cache/huggingface \
  -e HF_ENDPOINT=https://hf-mirror.com \
  -e HF_HUB_DISABLE_XET=1 \
  -e IMAGINAIRE_OUTPUT_ROOT=/workspace/outputs/imaginaire \
  cosmos-gr1-lora-phystoken bash -lc 'cd /workspace && pytest cosmos_predict2/_src/predict2/utils/optim_instantiate_test.py -v'
```

Expected: PASS with the current optimizer grouping, proving the frozen base is excluded.

- [ ] **Step 3: Commit Task 5**

```bash
git add cosmos_predict2/_src/predict2/utils/optim_instantiate_test.py
git commit -m "test: cover phystoken-only optimizer grouping"
```

---

### Task 6: Document PhysToken-Only GR1 Training

**Files:**
- Modify: `docs/post-training_video2world_gr00t_lora.md`

- [ ] **Step 1: Rename the old PhysToken section heading**

In `docs/post-training_video2world_gr00t_lora.md`, change:

```markdown
## GR1/Reason PhysToken two-step smoke (raw-space injection)
```

to:

```markdown
## GR1/Reason PhysToken joint LoRA smoke (historical baseline)
```

- [ ] **Step 2: Add the PhysToken-only recommended smoke command**

After the historical baseline smoke command block, add:

```markdown
## GR1/Reason PhysToken-only smoke (recommended)

This route keeps the Cosmos video generator frozen and trains only the PhysToken Resampler Branch. It uses Reason1 full-layer raw cross-attention embeddings (`100352 = 28 * 3584`) and appends zero-start PhysTokens before the existing `crossattn_proj`.

```bash
docker exec -e HF_HOME=/workspace/.cache/huggingface \
  -e HF_ENDPOINT=https://hf-mirror.com \
  -e HF_HUB_DISABLE_XET=1 \
  -e IMAGINAIRE_OUTPUT_ROOT=/workspace/outputs/imaginaire_phystoken_only_smoke_$(date +%Y%m%d_%H%M%S) \
  cosmos-gr1-lora-phystoken bash -lc '
set -euo pipefail
cd /workspace
git config --global --add safe.directory /workspace
LOCAL_CKPT=/workspace/.cache/huggingface/hub/models--nvidia--Cosmos-Predict2.5-2B/snapshots/15a82a2ec231bc318692aa0456a36537c806e7d4/base/post-trained/81edfebe-bd6a-4039-8c1d-737df1a790bf_ema_bf16.pt
CUDA_VISIBLE_DEVICES=4 torchrun --nproc_per_node=1 --master_port=12345 -m scripts.train \
  --config=cosmos_predict2/_src/predict2/configs/video2world/config.py -- \
  experiment=predict2_phystoken_only_training_2b_groot_gr1_480 \
  trainer.max_iter=2 \
  checkpoint.save_iter=1 \
  job.wandb_mode=disabled \
  checkpoint.load_path="$LOCAL_CKPT"
'
```
```

- [ ] **Step 3: Check the docs mention both experiment names**

Run:

```bash
docker exec -e HF_HOME=/workspace/.cache/huggingface \
  -e HF_ENDPOINT=https://hf-mirror.com \
  -e HF_HUB_DISABLE_XET=1 \
  -e IMAGINAIRE_OUTPUT_ROOT=/workspace/outputs/imaginaire \
  cosmos-gr1-lora-phystoken bash -lc 'cd /workspace && rg -n "predict2_lora_training_2b_groot_gr1_480_phys_token|predict2_phystoken_only_training_2b_groot_gr1_480|100352" docs/post-training_video2world_gr00t_lora.md'
```

Expected: output includes all three searched strings.

- [ ] **Step 4: Commit Task 6**

```bash
git add docs/post-training_video2world_gr00t_lora.md
git commit -m "docs: add gr1 phystoken-only training command"
```

---

### Task 7: Run Containerized Verification Suite

**Files:**
- No source changes

- [ ] **Step 1: Run focused pytest suite inside the GR1 Dockerfile container**

Run:

```bash
docker exec -e HF_HOME=/workspace/.cache/huggingface \
  -e HF_ENDPOINT=https://hf-mirror.com \
  -e HF_HUB_DISABLE_XET=1 \
  -e IMAGINAIRE_OUTPUT_ROOT=/workspace/outputs/imaginaire \
  cosmos-gr1-lora-phystoken bash -lc 'cd /workspace && pytest \
    cosmos_predict2/_src/predict2/models/phys_token_resampler_test.py \
    cosmos_predict2/_src/predict2/models/text2world_model_rectified_flow_phys_token_test.py \
    cosmos_predict2/_src/predict2/models/text2world_model_rectified_flow_train_boundary_test.py \
    cosmos_predict2/_src/predict2/models/text2world_model_rectified_flow_checkpoint_test.py \
    cosmos_predict2/_src/predict2/networks/minimal_v4_dit_phys_token_test.py \
    cosmos_predict2/_src/predict2/utils/optim_instantiate_test.py \
    cosmos_predict2/experiments/base/groot_lora_test.py \
    -v'
```

Expected: PASS.

- [ ] **Step 2: Resolve the new Hydra experiment inside the container**

Run:

```bash
docker exec -e HF_HOME=/workspace/.cache/huggingface \
  -e HF_ENDPOINT=https://hf-mirror.com \
  -e HF_HUB_DISABLE_XET=1 \
  -e IMAGINAIRE_OUTPUT_ROOT=/workspace/outputs/imaginaire \
  cosmos-gr1-lora-phystoken bash -lc 'cd /workspace && python - <<'"'"'PY'"'"'
from cosmos_predict2._src.imaginaire.utils.config_helper import override
from cosmos_predict2._src.predict2.configs.video2world.config import make_config

config = make_config()
config = override(config, ["--", "experiment=predict2_phystoken_only_training_2b_groot_gr1_480"])
model_config = config.model.config
assert config.job.group == "phystoken_only"
assert model_config.use_lora is False
assert model_config.use_phys_token is True
assert model_config.train_only_phys_token is True
assert model_config.phys_token_config.zero_init_output is True
assert 28 * model_config.phys_token_config.hidden_size == 100352
print("phystoken-only config ok")
PY'
```

Expected: prints `phystoken-only config ok`.

- [ ] **Step 3: Run a two-iteration smoke training inside the container**

Run after `datasets/benchmark_train/gr1/phys_cache` and `datasets/benchmark_train/gr1/reason1_embeddings` exist:

```bash
docker exec -e HF_HOME=/workspace/.cache/huggingface \
  -e HF_ENDPOINT=https://hf-mirror.com \
  -e HF_HUB_DISABLE_XET=1 \
  -e IMAGINAIRE_OUTPUT_ROOT=/workspace/outputs/imaginaire_phystoken_only_smoke \
  cosmos-gr1-lora-phystoken bash -lc 'cd /workspace && set -euo pipefail
LOCAL_CKPT=/workspace/.cache/huggingface/hub/models--nvidia--Cosmos-Predict2.5-2B/snapshots/15a82a2ec231bc318692aa0456a36537c806e7d4/base/post-trained/81edfebe-bd6a-4039-8c1d-737df1a790bf_ema_bf16.pt
CUDA_VISIBLE_DEVICES=4 torchrun --nproc_per_node=1 --master_port=12345 -m scripts.train \
  --config=cosmos_predict2/_src/predict2/configs/video2world/config.py -- \
  experiment=predict2_phystoken_only_training_2b_groot_gr1_480 \
  trainer.max_iter=2 \
  checkpoint.save_iter=1 \
  job.wandb_mode=disabled \
  checkpoint.load_path="$LOCAL_CKPT"'
```

Expected: training reaches iteration 2 and writes a checkpoint under `/workspace/outputs/imaginaire_phystoken_only_smoke/cosmos_predict_v2p5/phystoken_only/2b_groot_gr1_480_phystoken_only/checkpoints`.

- [ ] **Step 4: Confirm only intended files are changed**

Run:

```bash
git status --short
git log --oneline -6
```

Expected: source/doc changes are committed task-by-task; unrelated pre-existing local changes are still not staged.

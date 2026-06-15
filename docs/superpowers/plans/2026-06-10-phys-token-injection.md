# PhysToken Injection Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add model-side PhysToken resampling and cross-attention context injection for the GR00T LoRA PhysToken experiment.

**Architecture:** Attach a trainable Perceiver-style resampler to the Cosmos denoising network, include it in optimizer/checkpoint paths, append `[B, 64, 1024]` PhysTokens to T5 `crossattn_emb`, and create a separate GR00T LoRA experiment that loads `phys_decoder_states` from the cache path implemented by the cache plan.

**Tech Stack:** Python, PyTorch, Cosmos Predict2.5 LazyConfig/Hydra experiments, pytest.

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

- Create `cosmos_predict2/_src/predict2/models/phys_token_resampler.py`: Perceiver-style resampler.
- Create `cosmos_predict2/_src/predict2/models/phys_token_resampler_test.py`: resampler and context shape tests.
- Modify `cosmos_predict2/_src/predict2/utils/optim_instantiate.py`: split `phys_token_resampler` into a separate optimizer group and schedule all groups.
- Create `cosmos_predict2/_src/predict2/utils/optim_instantiate_test.py`: optimizer grouping test.
- Modify `cosmos_predict2/_src/predict2/models/text2world_model_rectified_flow.py`: instantiate and apply PhysTokens.
- Modify `cosmos_predict2/experiments/base/groot_lora.py`: add PhysToken GR00T experiment.
- Modify `cosmos_predict2/experiments/base/groot_lora_test.py`: config tests.

---

### Task 1: Add PhysToken Resampler

**Files:**
- Create: `cosmos_predict2/_src/predict2/models/phys_token_resampler.py`
- Test: `cosmos_predict2/_src/predict2/models/phys_token_resampler_test.py`

- [ ] **Step 1: Write resampler tests**

Create `cosmos_predict2/_src/predict2/models/phys_token_resampler_test.py`:

```python
import torch

from cosmos_predict2._src.predict2.models.phys_token_resampler import PhysTokenResampler


def test_phys_token_resampler_outputs_fixed_context_width():
    resampler = PhysTokenResampler(
        input_dim=2048,
        num_latents=64,
        d_model=1024,
        num_heads=8,
        num_layers=2,
        mlp_ratio=4,
        dropout=0.0,
        zero_init_output=True,
    )
    decoder_states = torch.randn(13, 2048, dtype=torch.float32)

    output = resampler(decoder_states)

    assert output.shape == (1, 64, 1024)


def test_phys_token_resampler_zero_output_init():
    resampler = PhysTokenResampler(
        input_dim=2048,
        num_latents=64,
        d_model=1024,
        num_heads=8,
        num_layers=2,
        mlp_ratio=4,
        dropout=0.0,
        zero_init_output=True,
    )
    decoder_states = torch.randn(9, 2048, dtype=torch.float32)

    output = resampler(decoder_states)

    assert torch.count_nonzero(output) == 0


def test_phys_tokens_append_to_t5_context():
    t5_crossattn_emb = torch.randn(1, 512, 1024)
    phys_tokens = torch.zeros(1, 64, 1024)

    crossattn_emb = torch.cat([t5_crossattn_emb, phys_tokens], dim=1)

    assert crossattn_emb.shape == (1, 576, 1024)
    assert torch.equal(crossattn_emb[:, :512], t5_crossattn_emb)
    assert torch.count_nonzero(crossattn_emb[:, 512:]) == 0
```

- [ ] **Step 2: Run tests to verify they fail**

Run:

```bash
pytest cosmos_predict2/_src/predict2/models/phys_token_resampler_test.py -q
```

Expected: FAIL because `phys_token_resampler.py` does not exist.

- [ ] **Step 3: Implement resampler**

Create `cosmos_predict2/_src/predict2/models/phys_token_resampler.py`:

```python
import torch
from torch import nn


class PhysTokenResamplerLayer(nn.Module):
    def __init__(self, d_model: int, num_heads: int, mlp_ratio: int, dropout: float) -> None:
        super().__init__()
        self.cross_attn_norm = nn.LayerNorm(d_model)
        self.input_norm = nn.LayerNorm(d_model)
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.mlp_norm = nn.LayerNorm(d_model)
        hidden_dim = d_model * mlp_ratio
        self.mlp = nn.Sequential(
            nn.Linear(d_model, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, latents: torch.Tensor, inputs: torch.Tensor) -> torch.Tensor:
        query = self.cross_attn_norm(latents)
        key_value = self.input_norm(inputs)
        attended, _ = self.cross_attn(query=query, key=key_value, value=key_value, need_weights=False)
        latents = latents + attended
        latents = latents + self.mlp(self.mlp_norm(latents))
        return latents


class PhysTokenResampler(nn.Module):
    def __init__(
        self,
        input_dim: int,
        num_latents: int = 64,
        d_model: int = 1024,
        num_heads: int = 8,
        num_layers: int = 2,
        mlp_ratio: int = 4,
        dropout: float = 0.0,
        zero_init_output: bool = True,
    ) -> None:
        super().__init__()
        self.input_proj = nn.Linear(input_dim, d_model)
        self.latent_queries = nn.Parameter(torch.randn(num_latents, d_model) * 0.02)
        self.layers = nn.ModuleList(
            [PhysTokenResamplerLayer(d_model, num_heads, mlp_ratio, dropout) for _ in range(num_layers)]
        )
        self.output_proj = nn.Linear(d_model, d_model)
        if zero_init_output:
            nn.init.zeros_(self.output_proj.weight)
            nn.init.zeros_(self.output_proj.bias)

    def forward(self, decoder_states: torch.Tensor) -> torch.Tensor:
        # The first GR00T PhysToken path assumes per-replica batch_size == 1.
        # Cache tensors are stored unpadded as [T_gen, D_qwen].
        if decoder_states.ndim == 2:
            decoder_states = decoder_states.unsqueeze(0)
        inputs = self.input_proj(decoder_states)
        latents = self.latent_queries.unsqueeze(0).expand(inputs.shape[0], -1, -1)
        for layer in self.layers:
            latents = layer(latents, inputs)
        return self.output_proj(latents)
```

- [ ] **Step 4: Run resampler tests**

Run:

```bash
pytest cosmos_predict2/_src/predict2/models/phys_token_resampler_test.py -q
```

Expected: PASS.

- [ ] **Step 5: Commit**

Do not commit unless the user explicitly requests commits. When commits are requested, use:

```bash
git add cosmos_predict2/_src/predict2/models/phys_token_resampler.py cosmos_predict2/_src/predict2/models/phys_token_resampler_test.py
git commit -m "feat: add PhysToken resampler"
```

---

### Task 2: Add PhysToken Optimizer Group

**Files:**
- Modify: `cosmos_predict2/_src/predict2/utils/optim_instantiate.py`
- Test: `cosmos_predict2/_src/predict2/utils/optim_instantiate_test.py`

- [ ] **Step 1: Write optimizer grouping test**

Create `cosmos_predict2/_src/predict2/utils/optim_instantiate_test.py`:

```python
from torch import nn

from cosmos_predict2._src.predict2.utils.optim_instantiate import get_base_optimizer


class DummyNetWithPhysTokenResampler(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.base = nn.Linear(4, 4)
        self.phys_token_resampler = nn.Linear(4, 4)


def test_phys_token_resampler_uses_separate_param_group():
    model = DummyNetWithPhysTokenResampler()

    optimizer = get_base_optimizer(model, lr=1e-3, weight_decay=0.01)

    assert len(optimizer.param_groups) == 2
    assert optimizer.param_groups[0]["lr"] == 1e-3
    assert optimizer.param_groups[1]["lr"] == 1e-3
    assert optimizer.param_groups[0]["weight_decay"] == 0.01
    assert optimizer.param_groups[1]["weight_decay"] == 0.01
```

- [ ] **Step 2: Run test to verify it fails**

Run:

```bash
pytest cosmos_predict2/_src/predict2/utils/optim_instantiate_test.py -q
```

Expected: FAIL because the optimizer currently creates one parameter group.

- [ ] **Step 3: Split PhysToken params in optimizer utility**

In `cosmos_predict2/_src/predict2/utils/optim_instantiate.py`, replace `get_regular_param_group` with:

```python
def get_regular_param_group(net: nn.Module):
    """
    Separate trainable parameters into base decay/no-decay groups and an optional
    PhysToken resampler group. The PhysToken group uses the same LR in the first
    experiment but remains separate for later LR ablations.
    """
    param_dict = {pn: p for pn, p in net.named_parameters()}
    param_dict = {pn: p for pn, p in param_dict.items() if p.requires_grad}

    phys_token_params = [p for n, p in param_dict.items() if n.startswith("phys_token_resampler.")]
    base_param_dict = {n: p for n, p in param_dict.items() if not n.startswith("phys_token_resampler.")}

    decay_params = [p for n, p in base_param_dict.items() if p.dim() >= 2]
    nodecay_params = [p for n, p in base_param_dict.items() if p.dim() < 2]
    return decay_params, nodecay_params, phys_token_params
```

Then update `get_base_optimizer`:

```python
    net_decay_param, net_nodecay_param, phys_token_param = get_regular_param_group(model)

    num_decay_params = sum(p.numel() for p in net_decay_param)
    num_nodecay_params = sum(p.numel() for p in net_nodecay_param)
    num_phys_token_params = sum(p.numel() for p in phys_token_param)
    net_param_total = num_decay_params + num_nodecay_params + num_phys_token_params
    log.critical(f"total num parameters : {net_param_total:,}")

    param_group = []
    base_params = net_decay_param + net_nodecay_param
    if base_params:
        param_group.append(
            {
                "params": base_params,
                "lr": lr,
                "weight_decay": weight_decay,
            }
        )
    if phys_token_param:
        param_group.append(
            {
                "params": phys_token_param,
                "lr": lr,
                "weight_decay": weight_decay,
            }
        )
```

- [ ] **Step 4: Make scheduler handle multiple groups**

In `get_base_scheduler`, compute group count and repeat the same schedule:

```python
    num_param_groups = len(optimizer.param_groups)

    return torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=[
            net_scheduler.schedule,
        ]
        * num_param_groups,
    )
```

- [ ] **Step 5: Run optimizer test**

Run:

```bash
pytest cosmos_predict2/_src/predict2/utils/optim_instantiate_test.py -q
```

Expected: PASS.

- [ ] **Step 6: Commit**

Do not commit unless the user explicitly requests commits. When commits are requested, use:

```bash
git add cosmos_predict2/_src/predict2/utils/optim_instantiate.py cosmos_predict2/_src/predict2/utils/optim_instantiate_test.py
git commit -m "feat: split PhysToken optimizer group"
```

---

### Task 3: Inject PhysTokens In Text2World Model

**Files:**
- Modify: `cosmos_predict2/_src/predict2/models/text2world_model_rectified_flow.py`
- Test: `cosmos_predict2/_src/predict2/models/phys_token_resampler_test.py`

- [ ] **Step 1: Import resampler**

In `cosmos_predict2/_src/predict2/models/text2world_model_rectified_flow.py`, add:

```python
from cosmos_predict2._src.predict2.models.phys_token_resampler import PhysTokenResampler
```

- [ ] **Step 2: Add resampler builder helper**

Add this method to `Text2WorldModelRectifiedFlow`:

```python
    def add_phys_token_resampler(self, net, device: str):
        if not getattr(self.config, "use_phys_token", False):
            return net
        phys_config = self.config.phys_token_config
        net.phys_token_resampler = PhysTokenResampler(
            input_dim=phys_config.input_dim,
            num_latents=phys_config.num_latents,
            d_model=phys_config.d_model,
            num_heads=phys_config.num_heads,
            num_layers=phys_config.num_layers,
            mlp_ratio=phys_config.mlp_ratio,
            dropout=phys_config.dropout,
            zero_init_output=phys_config.zero_init_output,
        ).to(device=device)
        return net
```

- [ ] **Step 3: Attach resampler inside `build_net`**

In `build_net`, insert this line immediately after the existing LoRA block in the `keep_on_cpu` branch:

```python
                net = self.add_phys_token_resampler(net, device="cpu")
```

Insert this line immediately after the existing LoRA block in the CUDA branch and before `if self.fsdp_device_mesh:`:

```python
                net = self.add_phys_token_resampler(net, device="cuda")
```

Do not attach the resampler after `self.net = self.build_net()`: if FSDP is enabled later, late-attached modules can bypass the wrapping path. `build_net` is also used with the `keep_on_cpu` argument for EMA, so this keeps the EMA model structurally aligned before `self.net_ema.requires_grad_(False)`.

- [ ] **Step 4: Add immutable condition injection helper**

Add:

```python
    def inject_phys_tokens(self, condition, data_batch: dict[str, torch.Tensor]):
        if not getattr(self.config, "use_phys_token", False):
            return condition
        phys_decoder_states = data_batch["phys_decoder_states"].to(
            device=condition.crossattn_emb.device,
            dtype=condition.crossattn_emb.dtype,
        )
        phys_tokens = self.net.phys_token_resampler(phys_decoder_states)
        kwargs = condition.to_dict(skip_underscore=False)
        kwargs["crossattn_emb"] = torch.cat([condition.crossattn_emb, phys_tokens], dim=1)
        return type(condition)(**kwargs)
```

`Text2WorldCondition` is a frozen dataclass, so do not assign to `condition.crossattn_emb` in place.

- [ ] **Step 5: Call injection during training**

In `forward`, immediately after:

```python
_, x0_B_C_T_H_W, condition = self.get_data_and_condition(data_batch)
```

add:

```python
        condition = self.inject_phys_tokens(condition, data_batch)
```

- [ ] **Step 6: Call injection during CFG sampling**

In `get_velocity_fn_from_batch`, after both branches are edited to the correct data type:

```python
        condition = condition.edit_data_type(DataType.IMAGE if is_image_batch else DataType.VIDEO)
        uncondition = uncondition.edit_data_type(DataType.IMAGE if is_image_batch else DataType.VIDEO)
```

add:

```python
        condition = self.inject_phys_tokens(condition, data_batch)
        uncondition = self.inject_phys_tokens(uncondition, data_batch)
```

This intentionally injects the same PhysTokens into both CFG branches. `generate_samples_from_batch` and `generate_samples_from_batch_lora` both call `get_velocity_fn_from_batch`, so both sampling paths are covered.

- [ ] **Step 7: Run model-adjacent tests**

Run:

```bash
pytest cosmos_predict2/_src/predict2/models/phys_token_resampler_test.py -q
pytest cosmos_predict2/_src/predict2/utils/optim_instantiate_test.py -q
```

Expected: PASS.

- [ ] **Step 8: Commit**

Do not commit unless the user explicitly requests commits. When commits are requested, use:

```bash
git add cosmos_predict2/_src/predict2/models/text2world_model_rectified_flow.py cosmos_predict2/_src/predict2/models/phys_token_resampler_test.py
git commit -m "feat: inject PhysTokens into text2world context"
```

---

### Task 4: Add PhysToken GR00T LoRA Experiment

**Files:**
- Modify: `cosmos_predict2/experiments/base/groot_lora.py`
- Modify: `cosmos_predict2/experiments/base/groot_lora_test.py`

- [ ] **Step 1: Confirm PhysX-Omni/Qwen hidden size**

Run this in the environment that can access the actual PhysX-Omni/Qwen checkpoint:

```bash
python -c "from transformers import AutoConfig; import os; cfg=AutoConfig.from_pretrained(os.environ['PHYSOMNI_MODEL_PATH']); text_cfg=getattr(cfg, 'text_config', cfg); print(text_cfg.hidden_size)"
```

Expected: prints `3584` for the intended Qwen2.5-VL-7B PhysX-Omni checkpoint. If it prints a different integer, stop and ask the user to confirm that value before editing `groot_lora.py`.

- [ ] **Step 2: Add config test**

Append to `cosmos_predict2/experiments/base/groot_lora_test.py`:

```python
def test_predict2_lora_training_2b_groot_gr1_480_phys_token_config():
    config = make_config()
    config = override(config, ["--", "experiment=predict2_lora_training_2b_groot_gr1_480_phys_token"])

    assert config.job.project == "cosmos_predict_v2p5"
    assert config.job.group == "lora"
    assert config.job.name == "2b_groot_gr1_480_phys_token"

    assert config.dataloader_train.dataset.dataset_dir == "datasets/benchmark_train/gr1"
    assert config.dataloader_train.dataset.phys_cache_dir == "phys_cache"
    assert config.dataloader_train.batch_size == 1

    model_config = config.model.config
    assert model_config.use_lora is True
    assert model_config.use_phys_token is True
    assert model_config.phys_token_config.input_dim == 3584
    assert model_config.phys_token_config.num_latents == 64
    assert model_config.phys_token_config.d_model == 1024
    assert model_config.phys_token_config.num_heads == 8
    assert model_config.phys_token_config.num_layers == 2
    assert model_config.phys_token_config.mlp_ratio == 4
    assert model_config.phys_token_config.dropout == 0.0
    assert model_config.phys_token_config.zero_init_output is True
```

- [ ] **Step 3: Run test to verify it fails**

Run:

```bash
pytest cosmos_predict2/experiments/base/groot_lora_test.py -q
```

Expected: FAIL because the PhysToken experiment is not registered.

- [ ] **Step 4: Add PhysToken dataset and experiment**

In `cosmos_predict2/experiments/base/groot_lora.py`, add:

```python
example_video_dataset_gr1_lora_phys_token = L(VideoDataset)(
    dataset_dir="datasets/benchmark_train/gr1",
    num_frames=93,
    video_size=(432, 768),
    phys_cache_dir="phys_cache",
)

dataloader_train_gr1_lora_phys_token = L(get_generic_dataloader)(
    dataset=example_video_dataset_gr1_lora_phys_token,
    sampler=L(get_sampler)(dataset=example_video_dataset_gr1_lora_phys_token),
    batch_size=1,
    drop_last=True,
    num_workers=4,
    pin_memory=True,
)
```

Add model override:

```python
_lora_model_phys_token = dict(
    config=dict(
        **_lora_model["config"],
        use_phys_token=True,
        phys_token_config=dict(
            input_dim=3584,
            num_latents=64,
            d_model=1024,
            num_heads=8,
            num_layers=2,
            mlp_ratio=4,
            dropout=0.0,
            zero_init_output=True,
        ),
    ),
)
```

Add experiment:

```python
predict2_lora_training_2b_groot_gr1_480_phys_token = dict(
    defaults=_lora_defaults,
    job=dict(
        project="cosmos_predict_v2p5",
        group="lora",
        name="2b_groot_gr1_480_phys_token",
    ),
    dataloader_train=dataloader_train_gr1_lora_phys_token,
    dataloader_val=None,
    checkpoint=_lora_checkpoint,
    optimizer=_lora_optimizer,
    scheduler=_lora_scheduler,
    trainer=_lora_trainer,
    model=_lora_model_phys_token,
    model_parallel=_lora_model_parallel,
)
```

Add the new experiment to the registration list:

```python
for _item in [
    predict2_lora_training_2b_groot_gr1_480_blog_aligned,
    predict2_lora_training_2b_groot_gr1_480_phys_token,
]:
```

- [ ] **Step 5: Run config tests**

Run:

```bash
pytest cosmos_predict2/experiments/base/groot_lora_test.py -q
```

Expected: PASS.

- [ ] **Step 6: Commit**

Do not commit unless the user explicitly requests commits. When commits are requested, use:

```bash
git add cosmos_predict2/experiments/base/groot_lora.py cosmos_predict2/experiments/base/groot_lora_test.py
git commit -m "feat: add GR00T PhysToken LoRA experiment"
```

---

### Task 5: End-to-End Injection Smoke

**Files:**
- No new files.

- [ ] **Step 1: Run fast tests**

Run:

```bash
pytest cosmos_predict2/_src/predict2/models/phys_token_resampler_test.py -q
pytest cosmos_predict2/_src/predict2/utils/optim_instantiate_test.py -q
pytest cosmos_predict2/experiments/base/groot_lora_test.py -q
```

Expected: PASS.

- [ ] **Step 2: Run a two-iteration training smoke**

Run after at least one cache file exists under `datasets/benchmark_train/gr1/phys_cache`:

```bash
CUDA_VISIBLE_DEVICES=0 torchrun --nproc_per_node=1 --master_port=12341 \
  -m scripts.train \
  --config=cosmos_predict2/_src/predict2/configs/video2world/config.py -- \
  experiment=predict2_lora_training_2b_groot_gr1_480_phys_token \
  trainer.max_iter=2 \
  checkpoint.save_iter=1 \
  job.wandb_mode=disabled
```

Expected: training starts, dataset logs skipped missing-cache samples, model consumes `phys_decoder_states`, and the run completes two iterations.

- [ ] **Step 3: Commit**

Do not commit unless the user explicitly requests commits. When commits are requested, use:

```bash
git status --short
git commit -m "test: smoke PhysToken injection path"
```

---

## Self-Review

- Spec coverage: This plan covers resampler architecture, zero-output initialization, optimizer grouping, immutable condition injection, CFG injection into both branches, separate GR00T experiment, and injection smoke testing.
- Placeholder scan: No placeholder values remain. Task 4 Step 1 verifies that the intended PhysX-Omni/Qwen checkpoint hidden size is `3584` before the experiment config is added.
- Type consistency: Raw cached states use `phys_decoder_states`; resampled outputs use `phys_tokens`; appended context remains `crossattn_emb`.

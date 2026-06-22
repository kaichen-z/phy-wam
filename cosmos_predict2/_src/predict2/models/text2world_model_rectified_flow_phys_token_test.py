from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from cosmos_predict2._src.predict2.conditioner import DataType, Text2WorldCondition
from cosmos_predict2._src.predict2.models.text2world_model_rectified_flow import (
    Text2WorldModelRectifiedFlow,
)


class ZeroPhysTokenResampler(nn.Module):
    def __init__(self, num_latents: int, output_dim: int):
        super().__init__()
        self.num_latents = num_latents
        self.output_dim = output_dim
        self.probe = nn.Parameter(torch.empty((), dtype=torch.float32))

    def forward(
        self, decoder_states_all_layers: torch.Tensor
    ) -> torch.Tensor:  # noqa: ARG002
        batch_size = (
            1
            if decoder_states_all_layers.ndim == 3
            else decoder_states_all_layers.shape[0]
        )
        return torch.zeros(
            batch_size,
            self.num_latents,
            self.output_dim,
            device=decoder_states_all_layers.device,
            dtype=decoder_states_all_layers.dtype,
        )


class FakeOnlinePhysTokenEncoder:
    """Stands in for the in-process PhysToken encoder: maps a raw frame to all-layer states."""

    def __init__(self, t_gen: int = 13, hidden_size: int = 3584):
        self.t_gen = t_gen
        self.hidden_size = hidden_size
        self.calls = []

    def compute_phys_decoder_states_online(
        self, image, sam3_text_prompts=None, sam3_confidence_threshold=None
    ) -> torch.Tensor:
        self.calls.append((image, sam3_text_prompts, sam3_confidence_threshold))
        return torch.randn(28, self.t_gen, self.hidden_size)


class SkippingOnlinePhysTokenEncoder:
    """No-mask outcome: SAM3 ran but found nothing, so there are no decoder states."""

    def __init__(self):
        self.calls = []

    def compute_phys_decoder_states_online(
        self, image, sam3_text_prompts=None, sam3_confidence_threshold=None
    ) -> None:
        self.calls.append((image, sam3_text_prompts, sam3_confidence_threshold))
        return None


def _build_model(
    use_phys_token: bool = True, with_encoder: bool = True
) -> Text2WorldModelRectifiedFlow:
    model = Text2WorldModelRectifiedFlow.__new__(Text2WorldModelRectifiedFlow)
    nn.Module.__init__(model)
    model.config = SimpleNamespace(use_phys_token=use_phys_token)
    model.phys_token_resampler = ZeroPhysTokenResampler(
        num_latents=64, output_dim=100352
    )
    model.phys_token_encoder = FakeOnlinePhysTokenEncoder() if with_encoder else None
    return model


def _phys_data_batch():
    return {"phys_input_image": torch.zeros(1, 3, 64, 64, dtype=torch.uint8)}


def test_inject_phys_tokens_appends_raw_100352_tokens_without_mutating_condition():
    model = _build_model()
    condition = Text2WorldCondition(
        crossattn_emb=torch.randn(1, 512, 100352), data_type=DataType.VIDEO
    )
    data_batch = _phys_data_batch()

    updated = model.inject_phys_tokens(condition, data_batch)

    assert updated is not condition
    assert condition.crossattn_emb.shape == (1, 512, 100352)
    assert updated.crossattn_emb.shape == (1, 576, 100352)
    assert torch.equal(updated.crossattn_emb[:, :512], condition.crossattn_emb)
    assert torch.count_nonzero(updated.crossattn_emb[:, 512:]) == 0


def test_inject_phys_tokens_uses_shared_phys_tokens_for_cfg_pairs():
    model = _build_model()
    condition = Text2WorldCondition(
        crossattn_emb=torch.randn(1, 512, 100352), data_type=DataType.VIDEO
    )
    uncondition = Text2WorldCondition(
        crossattn_emb=torch.randn(1, 512, 100352), data_type=DataType.VIDEO
    )
    data_batch = _phys_data_batch()

    phys_tokens = model._compute_phys_tokens(condition, data_batch)
    condition = model.inject_phys_tokens(condition, data_batch, phys_tokens)
    uncondition = model.inject_phys_tokens(uncondition, data_batch, phys_tokens)

    assert torch.equal(
        condition.crossattn_emb[:, 512:], uncondition.crossattn_emb[:, 512:]
    )
    # The shared PhysTokens are computed by a single online encoder call, not per CFG branch.
    assert len(model.phys_token_encoder.calls) == 1


def test_compute_phys_tokens_passes_sam3_manifest_fields_to_online_encoder():
    model = _build_model()
    condition = Text2WorldCondition(
        crossattn_emb=torch.randn(1, 512, 100352), data_type=DataType.VIDEO
    )
    data_batch = {
        "phys_input_image": torch.zeros(1, 3, 64, 64, dtype=torch.uint8),
        "ai_caption": ["Use the right hand to pick up green bok choy."],
        "sam3_text_prompts": ['[["green bok choy"], ["wire basket", "basket"]]'],
        "sam3_confidence_threshold": torch.tensor([0.2]),
    }

    model._compute_phys_tokens(condition, data_batch)

    image, sam3_text_prompts, sam3_confidence_threshold = (
        model.phys_token_encoder.calls[0]
    )
    assert image is data_batch["phys_input_image"]
    assert sam3_text_prompts == data_batch["sam3_text_prompts"]
    assert sam3_confidence_threshold is data_batch["sam3_confidence_threshold"]


def test_inject_phys_tokens_noop_when_disabled():
    model = _build_model(use_phys_token=False)
    condition = Text2WorldCondition(
        crossattn_emb=torch.randn(1, 2, 1024), data_type=DataType.VIDEO
    )
    data_batch = _phys_data_batch()

    updated = model.inject_phys_tokens(condition, data_batch)

    assert updated is condition


def test_compute_phys_tokens_returns_none_when_sam3_finds_no_mask():
    """SAM3 ran but produced no usable mask: skip injection instead of erroring or fabricating."""
    model = _build_model()
    model.phys_token_encoder = SkippingOnlinePhysTokenEncoder()
    condition = Text2WorldCondition(
        crossattn_emb=torch.randn(1, 512, 100352), data_type=DataType.VIDEO
    )

    assert model._compute_phys_tokens(condition, _phys_data_batch()) is None


def test_inject_phys_tokens_falls_back_to_pure_reason1_when_sam3_finds_no_mask():
    """Ordinary path: a no-mask sample keeps the cross-attention context as pure Reason1."""
    model = _build_model()
    model.phys_token_encoder = SkippingOnlinePhysTokenEncoder()
    condition = Text2WorldCondition(
        crossattn_emb=torch.randn(1, 512, 100352), data_type=DataType.VIDEO
    )

    updated = model.inject_phys_tokens(condition, _phys_data_batch())

    # No PhysTokens appended: the condition object is returned unchanged.
    assert updated is condition


def test_phys_token_no_update_anchor_is_zero_and_keeps_backward_alive():
    """PhysToken-only no-mask step: backward must succeed with zero gradient to the resampler."""
    model = Text2WorldModelRectifiedFlow.__new__(Text2WorldModelRectifiedFlow)
    nn.Module.__init__(model)
    resampler = nn.Linear(3, 3)
    model.phys_token_resampler = resampler

    anchor = model._phys_token_no_update_anchor()
    assert anchor.requires_grad
    assert float(anchor.detach()) == 0.0

    # A frozen Cosmos net leaves the loss without a trainable leaf; the anchor revives backward
    # while contributing exactly zero gradient, so the resampler is not updated by this sample.
    frozen_loss = torch.tensor(2.5)  # requires_grad=False, mimics the frozen-net loss
    total = frozen_loss + anchor
    assert total.requires_grad

    total.backward()
    for param in resampler.parameters():
        assert param.grad is not None
        assert torch.count_nonzero(param.grad) == 0


def test_compute_phys_tokens_requires_phys_input_image():
    model = _build_model()
    condition = Text2WorldCondition(
        crossattn_emb=torch.randn(1, 512, 100352), data_type=DataType.VIDEO
    )
    data_batch = {}

    with pytest.raises(RuntimeError, match="requires phys_input_image"):
        model.inject_phys_tokens(condition, data_batch)


def test_compute_phys_tokens_requires_online_encoder():
    model = _build_model(with_encoder=False)
    condition = Text2WorldCondition(
        crossattn_emb=torch.randn(1, 512, 100352), data_type=DataType.VIDEO
    )
    data_batch = _phys_data_batch()

    with pytest.raises(RuntimeError, match="no online PhysToken encoder is"):
        model.inject_phys_tokens(condition, data_batch)


def test_compute_phys_tokens_rejects_legacy_cache_only_input():
    """Offline phys_decoder_states_all_layers is no longer a supported execution mode."""
    model = _build_model()
    condition = Text2WorldCondition(
        crossattn_emb=torch.randn(1, 512, 100352), data_type=DataType.VIDEO
    )
    data_batch = {"phys_decoder_states_all_layers": torch.randn(28, 13, 3584)}

    with pytest.raises(RuntimeError, match="requires phys_input_image"):
        model.inject_phys_tokens(condition, data_batch)


def _build_model_for_resampler_construction(
    phys_token_config,
) -> Text2WorldModelRectifiedFlow:
    """Model double whose only initialized state is what add_phys_token_resampler needs."""
    model = Text2WorldModelRectifiedFlow.__new__(Text2WorldModelRectifiedFlow)
    nn.Module.__init__(model)
    model.tensor_kwargs = {"dtype": torch.float32}
    model.config = SimpleNamespace(
        use_phys_token=True, phys_token_config=phys_token_config
    )
    return model


def _small_phys_token_config(**overrides) -> SimpleNamespace:
    base = dict(
        num_latents=4,
        num_layers=2,
        hidden_size=56,
        num_attention_heads=7,
        num_key_value_heads=1,
        layer_mixer_ratio=4,
    )
    base.update(overrides)
    return SimpleNamespace(**base)


def test_add_phys_token_resampler_forwards_zero_init_output_true_from_config():
    model = _build_model_for_resampler_construction(
        _small_phys_token_config(zero_init_output=True)
    )

    model.add_phys_token_resampler(device="cpu")

    # The config flag must reach the constructed resampler and produce the zero-start connector.
    assert model.phys_token_resampler.zero_init_output is True
    assert torch.count_nonzero(model.phys_token_resampler.latent_queries) == 0
    for block in model.phys_token_resampler.layers:
        assert torch.count_nonzero(block.cross_attn.o_proj.weight) == 0


def test_add_phys_token_resampler_defaults_zero_init_output_false_when_absent():
    # Backward compatibility: configs that predate the zero_init_output field behave as False.
    model = _build_model_for_resampler_construction(_small_phys_token_config())

    model.add_phys_token_resampler(device="cpu")

    assert model.phys_token_resampler.zero_init_output is False
    assert torch.count_nonzero(model.phys_token_resampler.latent_queries) > 0

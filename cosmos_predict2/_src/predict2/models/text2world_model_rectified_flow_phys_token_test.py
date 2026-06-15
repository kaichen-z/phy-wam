from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from cosmos_predict2._src.predict2.conditioner import DataType, Text2WorldCondition
from cosmos_predict2._src.predict2.models.text2world_model_rectified_flow import Text2WorldModelRectifiedFlow


class ZeroPhysTokenResampler(nn.Module):
    def __init__(self, num_latents: int, output_dim: int):
        super().__init__()
        self.num_latents = num_latents
        self.output_dim = output_dim
        self.probe = nn.Parameter(torch.empty((), dtype=torch.float32))

    def forward(self, decoder_states_all_layers: torch.Tensor) -> torch.Tensor:  # noqa: ARG002
        batch_size = 1 if decoder_states_all_layers.ndim == 3 else decoder_states_all_layers.shape[0]
        return torch.zeros(
            batch_size,
            self.num_latents,
            self.output_dim,
            device=decoder_states_all_layers.device,
            dtype=decoder_states_all_layers.dtype,
        )


def _build_model(use_phys_token: bool = True) -> Text2WorldModelRectifiedFlow:
    model = Text2WorldModelRectifiedFlow.__new__(Text2WorldModelRectifiedFlow)
    nn.Module.__init__(model)
    model.config = SimpleNamespace(use_phys_token=use_phys_token)
    model.phys_token_resampler = ZeroPhysTokenResampler(num_latents=64, output_dim=100352)
    return model


def test_inject_phys_tokens_appends_raw_100352_tokens_without_mutating_condition():
    model = _build_model()
    condition = Text2WorldCondition(crossattn_emb=torch.randn(1, 512, 100352), data_type=DataType.VIDEO)
    data_batch = {"phys_decoder_states_all_layers": torch.randn(28, 13, 3584)}

    updated = model.inject_phys_tokens(condition, data_batch)

    assert updated is not condition
    assert condition.crossattn_emb.shape == (1, 512, 100352)
    assert updated.crossattn_emb.shape == (1, 576, 100352)
    assert torch.equal(updated.crossattn_emb[:, :512], condition.crossattn_emb)
    assert torch.count_nonzero(updated.crossattn_emb[:, 512:]) == 0


def test_inject_phys_tokens_uses_shared_phys_tokens_for_cfg_pairs():
    model = _build_model()
    condition = Text2WorldCondition(crossattn_emb=torch.randn(1, 512, 100352), data_type=DataType.VIDEO)
    uncondition = Text2WorldCondition(crossattn_emb=torch.randn(1, 512, 100352), data_type=DataType.VIDEO)
    data_batch = {"phys_decoder_states_all_layers": torch.randn(28, 13, 3584)}

    phys_tokens = model._compute_phys_tokens(condition, data_batch)
    condition = model.inject_phys_tokens(condition, data_batch, phys_tokens)
    uncondition = model.inject_phys_tokens(uncondition, data_batch, phys_tokens)

    assert torch.equal(condition.crossattn_emb[:, 512:], uncondition.crossattn_emb[:, 512:])


def test_inject_phys_tokens_noop_when_disabled():
    model = _build_model(use_phys_token=False)
    condition = Text2WorldCondition(crossattn_emb=torch.randn(1, 2, 1024), data_type=DataType.VIDEO)
    data_batch = {"phys_decoder_states_all_layers": torch.randn(28, 7, 3584)}

    updated = model.inject_phys_tokens(condition, data_batch)

    assert updated is condition


def test_compute_phys_tokens_requires_all_layer_states():
    model = _build_model()
    condition = Text2WorldCondition(crossattn_emb=torch.randn(1, 512, 100352), data_type=DataType.VIDEO)
    data_batch = {}

    with pytest.raises(RuntimeError, match="requires phys_decoder_states_all_layers"):
        model.inject_phys_tokens(condition, data_batch)


def _build_model_for_resampler_construction(phys_token_config) -> Text2WorldModelRectifiedFlow:
    """Model double whose only initialized state is what add_phys_token_resampler needs."""
    model = Text2WorldModelRectifiedFlow.__new__(Text2WorldModelRectifiedFlow)
    nn.Module.__init__(model)
    model.tensor_kwargs = {"dtype": torch.float32}
    model.config = SimpleNamespace(use_phys_token=True, phys_token_config=phys_token_config)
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
    model = _build_model_for_resampler_construction(_small_phys_token_config(zero_init_output=True))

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

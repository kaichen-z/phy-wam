from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from cosmos_predict2._src.predict2.conditioner import DataType, Text2WorldCondition
from cosmos_predict2._src.predict2.models.text2world_model_rectified_flow import Text2WorldModelRectifiedFlow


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


def test_compute_phys_tokens_requires_all_layer_states_for_all_layer_resampler():
    model = _build_model()
    condition = Text2WorldCondition(crossattn_emb=torch.randn(1, 512, 100352), data_type=DataType.VIDEO)
    data_batch = {"phys_decoder_states": torch.randn(13, 3584)}

    with pytest.raises(RuntimeError, match="requires phys_decoder_states_all_layers"):
        model.inject_phys_tokens(condition, data_batch)

from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from cosmos_predict2._src.predict2.conditioner import DataType, Text2WorldCondition
from cosmos_predict2._src.predict2.models.text2world_model_rectified_flow import (
    Text2WorldModelRectifiedFlow,
)
from cosmos_predict2._src.predict2.models.video2world_model_rectified_flow import (
    Video2WorldModelRectifiedFlow,
)


class ZeroResNetTokenResampler(nn.Module):
    def __init__(self, num_latents: int = 64, output_dim: int = 1024):
        super().__init__()
        self.num_latents = num_latents
        self.output_dim = output_dim
        self.probe = nn.Parameter(torch.empty((), dtype=torch.float32))
        self.calls = []

    def forward(self, visual_tokens: torch.Tensor) -> torch.Tensor:
        self.calls.append(visual_tokens)
        return torch.zeros(
            visual_tokens.shape[0],
            self.num_latents,
            self.output_dim,
            device=visual_tokens.device,
            dtype=visual_tokens.dtype,
        )


class FakeOnlineResNetTokenEncoder:
    def __init__(self):
        self.calls = []

    def compute_resnet_tokens_online(
        self, image, sam3_text_prompts=None, sam3_confidence_threshold=None
    ) -> torch.Tensor:
        self.calls.append((image, sam3_text_prompts, sam3_confidence_threshold))
        return torch.randn(1, 256, 1024)


class SkippingOnlineResNetTokenEncoder:
    def __init__(self):
        self.calls = []

    def compute_resnet_tokens_online(self, image, sam3_text_prompts=None, sam3_confidence_threshold=None) -> None:
        self.calls.append((image, sam3_text_prompts, sam3_confidence_threshold))
        return None


class RecordingNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.kwargs = None

    def forward(self, **kwargs):
        self.kwargs = kwargs
        return kwargs["x_B_C_T_H_W"] * 0


def _build_model(use_resnet_token: bool = True, with_encoder: bool = True) -> Text2WorldModelRectifiedFlow:
    model = Text2WorldModelRectifiedFlow.__new__(Text2WorldModelRectifiedFlow)
    nn.Module.__init__(model)
    model.config = SimpleNamespace(use_resnet_token=use_resnet_token)
    model.resnet_token_resampler = ZeroResNetTokenResampler()
    model.resnet_token_encoder = FakeOnlineResNetTokenEncoder() if with_encoder else None
    return model


def _condition() -> Text2WorldCondition:
    return Text2WorldCondition(crossattn_emb=torch.randn(1, 512, 1024), data_type=DataType.VIDEO)


def _phys_input_batch():
    return {"phys_input_image": torch.zeros(1, 3, 64, 64, dtype=torch.uint8)}


def test_compute_resnet_tokens_uses_phys_input_image_fallback_and_returns_projected_width():
    model = _build_model()
    condition = _condition()
    data_batch = _phys_input_batch()

    tokens = model._compute_resnet_tokens(condition, data_batch)

    assert tokens.shape == (1, 64, 1024)
    assert tokens.dtype == condition.crossattn_emb.dtype
    image, sam3_text_prompts, sam3_confidence_threshold = model.resnet_token_encoder.calls[0]
    assert image is data_batch["phys_input_image"]
    assert sam3_text_prompts is None
    assert sam3_confidence_threshold is None
    assert model.resnet_token_resampler.calls[0].shape == (1, 256, 1024)


def test_compute_resnet_tokens_prefers_resnet_input_image_when_present():
    model = _build_model()
    condition = _condition()
    data_batch = {
        "phys_input_image": torch.ones(1, 3, 64, 64, dtype=torch.uint8),
        "resnet_input_image": torch.zeros(1, 3, 64, 64, dtype=torch.uint8),
    }

    model._compute_resnet_tokens(condition, data_batch)

    image, _, _ = model.resnet_token_encoder.calls[0]
    assert image is data_batch["resnet_input_image"]


def test_compute_resnet_tokens_passes_sam3_manifest_fields_to_online_encoder():
    model = _build_model()
    condition = _condition()
    data_batch = {
        "phys_input_image": torch.zeros(1, 3, 64, 64, dtype=torch.uint8),
        "sam3_text_prompts": ['[["green bok choy"], ["wire basket", "basket"]]'],
        "sam3_confidence_threshold": torch.tensor([0.2]),
    }

    model._compute_resnet_tokens(condition, data_batch)

    image, sam3_text_prompts, sam3_confidence_threshold = model.resnet_token_encoder.calls[0]
    assert image is data_batch["phys_input_image"]
    assert sam3_text_prompts == data_batch["sam3_text_prompts"]
    assert sam3_confidence_threshold is data_batch["sam3_confidence_threshold"]


def test_compute_resnet_tokens_noop_when_disabled():
    model = _build_model(use_resnet_token=False)

    assert model._compute_resnet_tokens(_condition(), _phys_input_batch()) is None


def test_compute_resnet_tokens_returns_none_when_sam3_finds_no_mask():
    model = _build_model()
    model.resnet_token_encoder = SkippingOnlineResNetTokenEncoder()

    assert model._compute_resnet_tokens(_condition(), _phys_input_batch()) is None


def test_resnet_token_no_update_anchor_is_zero_and_keeps_backward_alive():
    model = Text2WorldModelRectifiedFlow.__new__(Text2WorldModelRectifiedFlow)
    nn.Module.__init__(model)
    resampler = nn.Linear(3, 3)
    model.resnet_token_resampler = resampler

    anchor = model._resnet_token_no_update_anchor()
    assert anchor.requires_grad
    assert float(anchor.detach()) == 0.0

    total = torch.tensor(2.5) + anchor
    assert total.requires_grad

    total.backward()
    for param in resampler.parameters():
        assert param.grad is not None
        assert torch.count_nonzero(param.grad) == 0


def test_compute_resnet_tokens_requires_input_image():
    model = _build_model()

    with pytest.raises(RuntimeError, match="requires resnet_input_image or phys_input_image"):
        model._compute_resnet_tokens(_condition(), {})


def test_compute_resnet_tokens_requires_online_encoder():
    model = _build_model(with_encoder=False)

    with pytest.raises(RuntimeError, match="no online ResNet token"):
        model._compute_resnet_tokens(_condition(), _phys_input_batch())


def test_video2world_denoise_passes_resnet_tokens_to_network():
    model = Video2WorldModelRectifiedFlow.__new__(Video2WorldModelRectifiedFlow)
    nn.Module.__init__(model)
    model.config = SimpleNamespace()
    model.tensor_kwargs = {"device": "cpu", "dtype": torch.float32}
    model.net = RecordingNet()
    condition = Text2WorldCondition(
        crossattn_emb=torch.randn(1, 2, 1024),
        data_type=DataType.IMAGE,
    )
    resnet_tokens = torch.randn(1, 64, 1024)

    output = model.denoise(
        noise=torch.randn(1, 4, 1, 2, 2),
        xt_B_C_T_H_W=torch.randn(1, 4, 1, 2, 2),
        timesteps_B_T=torch.tensor([[10.0]]),
        condition=condition,
        resnet_tokens=resnet_tokens,
    )

    assert output.shape == (1, 4, 1, 2, 2)
    assert model.net.kwargs["resnet_tokens"] is resnet_tokens


def test_video2world_denoise_enables_input_grad_for_resnet_token_only_training():
    model = Video2WorldModelRectifiedFlow.__new__(Video2WorldModelRectifiedFlow)
    nn.Module.__init__(model)
    model.config = SimpleNamespace(train_only_resnet_token=True)
    model.tensor_kwargs = {"device": "cpu", "dtype": torch.float32}
    model.net = RecordingNet()
    condition = Text2WorldCondition(
        crossattn_emb=torch.randn(1, 2, 1024),
        data_type=DataType.IMAGE,
    )
    resnet_tokens = torch.randn(1, 64, 1024, requires_grad=True)

    output = model.denoise(
        noise=torch.randn(1, 4, 1, 2, 2),
        xt_B_C_T_H_W=torch.randn(1, 4, 1, 2, 2),
        timesteps_B_T=torch.tensor([[10.0]]),
        condition=condition,
        resnet_tokens=resnet_tokens,
    )

    assert model.net.kwargs["resnet_tokens"] is resnet_tokens
    assert model.net.kwargs["x_B_C_T_H_W"].requires_grad
    assert output.requires_grad


def _build_model_for_resampler_construction(resnet_token_config):
    model = Text2WorldModelRectifiedFlow.__new__(Text2WorldModelRectifiedFlow)
    nn.Module.__init__(model)
    model.tensor_kwargs = {"dtype": torch.float32}
    model.config = SimpleNamespace(use_resnet_token=True, resnet_token_config=resnet_token_config)
    return model


def _small_resnet_token_config(**overrides) -> SimpleNamespace:
    base = dict(
        num_latents=4,
        num_layers=2,
        hidden_size=32,
        num_attention_heads=4,
        num_key_value_heads=1,
        mlp_ratio=2,
    )
    base.update(overrides)
    return SimpleNamespace(**base)


def test_add_resnet_token_resampler_forwards_zero_init_output_true_from_config():
    model = _build_model_for_resampler_construction(_small_resnet_token_config(zero_init_output=True))

    model.add_resnet_token_resampler(device="cpu")

    assert model.resnet_token_resampler.zero_init_output is True
    assert torch.count_nonzero(model.resnet_token_resampler.output_proj.weight) == 0
    assert torch.count_nonzero(model.resnet_token_resampler.output_proj.bias) == 0


def test_add_resnet_token_resampler_defaults_zero_init_output_false_when_absent():
    model = _build_model_for_resampler_construction(_small_resnet_token_config())

    model.add_resnet_token_resampler(device="cpu")

    assert model.resnet_token_resampler.zero_init_output is False
    assert torch.count_nonzero(model.resnet_token_resampler.output_proj.weight) > 0

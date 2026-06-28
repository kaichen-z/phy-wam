from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from cosmos_predict2._src.predict2.models.text2world_model_rectified_flow import (
    Text2WorldModelRectifiedFlow,
)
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
        train_only_resnet_token=False,
        use_resnet_token=False,
        use_lora=use_lora,
        use_dora=use_dora,
    )
    model.net = nn.Linear(4, 4)
    model.phys_token_resampler = nn.Linear(4, 4)
    return model


def _build_resnet_model(
    *,
    train_only_resnet_token: bool = True,
    use_resnet_token: bool = True,
    train_only_phys_token: bool = False,
    use_lora: bool = False,
    use_dora: bool = False,
) -> Text2WorldModelRectifiedFlow:
    model = Text2WorldModelRectifiedFlow.__new__(Text2WorldModelRectifiedFlow)
    nn.Module.__init__(model)
    model.config = SimpleNamespace(
        train_only_phys_token=train_only_phys_token,
        use_phys_token=False,
        train_only_resnet_token=train_only_resnet_token,
        use_resnet_token=use_resnet_token,
        use_lora=use_lora,
        use_dora=use_dora,
    )
    model.net = nn.Linear(4, 4)
    model.resnet_token_resampler = nn.Linear(4, 4)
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


def test_train_only_resnet_token_rejects_disabled_resnet_token():
    model = _build_resnet_model(use_resnet_token=False)

    with pytest.raises(ValueError, match="requires use_resnet_token=True"):
        model._validate_resnet_token_only_config()


def test_train_only_resnet_token_rejects_lora_or_dora():
    lora_model = _build_resnet_model(use_lora=True)
    dora_model = _build_resnet_model(use_dora=True)

    with pytest.raises(ValueError, match="does not create LoRA or DoRA"):
        lora_model._validate_resnet_token_only_config()
    with pytest.raises(ValueError, match="does not create LoRA or DoRA"):
        dora_model._validate_resnet_token_only_config()


def test_train_only_resnet_token_rejects_phys_token_only_boundary():
    model = _build_resnet_model(train_only_phys_token=True)

    with pytest.raises(ValueError, match="mutually exclusive"):
        model._validate_resnet_token_only_config()


def test_apply_resnet_token_only_training_boundary_freezes_net_and_keeps_resampler_trainable():
    model = _build_resnet_model()

    model._apply_resnet_token_only_training_boundary()

    assert all(not param.requires_grad for param in model.net.parameters())
    assert all(param.requires_grad for param in model.resnet_token_resampler.parameters())
    assert [name for name, param in model.named_parameters() if param.requires_grad] == [
        "resnet_token_resampler.weight",
        "resnet_token_resampler.bias",
    ]


def test_train_only_resnet_token_assertion_rejects_non_resampler_trainable_parameters():
    model = _build_resnet_model()
    model.resnet_token_resampler.requires_grad_(False)

    with pytest.raises(RuntimeError, match="net.weight"):
        model._assert_only_resnet_token_trainable()


def test_resnet_token_only_optimizer_sees_only_resampler_parameters_after_boundary():
    model = _build_resnet_model()
    model._apply_resnet_token_only_training_boundary()

    optimizer = get_base_optimizer(model, lr=1e-3, weight_decay=0.01)

    assert len(optimizer.param_groups) == 1
    assert [id(param) for param in optimizer.param_groups[0]["params"]] == [
        id(param) for param in model.resnet_token_resampler.parameters()
    ]


def test_clip_grad_norm_includes_resnet_token_resampler_when_train_only():
    model = _build_resnet_model()
    model._apply_resnet_token_only_training_boundary()
    for param in model.resnet_token_resampler.parameters():
        param.grad = torch.ones_like(param)

    total_norm = model.clip_grad_norm_(max_norm=0.1)

    assert total_norm > 0
    clipped_norm = torch.linalg.vector_norm(
        torch.stack([param.grad.norm() for param in model.resnet_token_resampler.parameters()])
    )
    assert float(clipped_norm) <= 0.10001

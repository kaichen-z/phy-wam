from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from cosmos_predict2._src.predict2.models.text2world_model_rectified_flow import Text2WorldModelRectifiedFlow


def _build_model(
    *,
    with_phys_token_resampler: bool = True,
    with_resnet_token_resampler: bool = False,
    ema_enabled: bool = False,
) -> Text2WorldModelRectifiedFlow:
    """Lightweight model double exercising only the overridden state_dict/load_state_dict routing.

    ``self.net`` and ``self.phys_token_resampler`` are tiny Linears: the routing/strict semantics
    under test depend on submodule key prefixes, not on the real DiT or resampler internals (those
    are covered by phys_token_resampler_test.py).
    """
    model = Text2WorldModelRectifiedFlow.__new__(Text2WorldModelRectifiedFlow)
    nn.Module.__init__(model)
    model.config = SimpleNamespace(ema=SimpleNamespace(enabled=ema_enabled))
    model.net = nn.Linear(4, 4)
    if with_phys_token_resampler:
        model.phys_token_resampler = nn.Linear(4, 4)
    if with_resnet_token_resampler:
        model.resnet_token_resampler = nn.Linear(4, 4)
    return model


def test_state_dict_includes_phys_token_resampler_keys():
    model = _build_model()

    state_dict = model.state_dict()

    assert "net.weight" in state_dict and "net.bias" in state_dict
    assert "phys_token_resampler.weight" in state_dict
    assert "phys_token_resampler.bias" in state_dict


def test_state_dict_includes_resnet_token_resampler_keys_when_branch_present():
    model = _build_model(with_resnet_token_resampler=True)

    state_dict = model.state_dict()

    assert "net.weight" in state_dict and "net.bias" in state_dict
    assert "resnet_token_resampler.weight" in state_dict
    assert "resnet_token_resampler.bias" in state_dict


def test_state_dict_omits_phys_token_resampler_keys_when_branch_absent():
    model = _build_model(with_phys_token_resampler=False)

    state_dict = model.state_dict()

    assert "net.weight" in state_dict
    assert not any(key.startswith("phys_token_resampler.") for key in state_dict)
    assert not any(key.startswith("resnet_token_resampler.") for key in state_dict)


def test_load_base_checkpoint_without_phys_keys_is_allowed_and_reports_missing():
    # A base/post-trained checkpoint contains only net.* keys (no PhysToken branch).
    base_state = _build_model(with_phys_token_resampler=False).state_dict()

    model = _build_model()
    with torch.no_grad():
        for param in model.net.parameters():
            param.fill_(123.0)

    result = model.load_state_dict(base_state, strict=True)

    # The frozen Cosmos net is restored from the base checkpoint.
    assert torch.equal(model.net.weight, base_state["net.weight"])
    assert torch.equal(model.net.bias, base_state["net.bias"])
    # The newly-initialized PhysToken branch is absent from the base checkpoint: surfaced as
    # missing rather than raising, and no unrelated unexpected keys appear.
    assert "phys_token_resampler.weight" in result.missing_keys
    assert "phys_token_resampler.bias" in result.missing_keys
    assert result.unexpected_keys == []


def test_load_strict_surfaces_unrelated_missing_net_key():
    # An unrelated missing net key must still fail loudly in strict mode (not be swallowed by the
    # PhysToken branch's non-strict handling).
    model = _build_model()
    incomplete_state = {"net.weight": torch.zeros(4, 4)}  # missing net.bias

    with pytest.raises(RuntimeError, match="bias"):
        model.load_state_dict(incomplete_state, strict=True)


def test_load_restores_phys_token_resampler_weights():
    source = _build_model()
    with torch.no_grad():
        source.net.weight.fill_(2.0)
        source.net.bias.fill_(3.0)
        source.phys_token_resampler.weight.fill_(7.0)
        source.phys_token_resampler.bias.fill_(9.0)
    full_state = source.state_dict()

    model = _build_model()
    result = model.load_state_dict(full_state, strict=True)

    assert torch.equal(model.phys_token_resampler.weight, source.phys_token_resampler.weight)
    assert torch.equal(model.phys_token_resampler.bias, source.phys_token_resampler.bias)
    assert torch.equal(model.net.weight, source.net.weight)
    assert result.missing_keys == []
    assert result.unexpected_keys == []


def test_load_restores_resnet_token_resampler_weights():
    source = _build_model(with_resnet_token_resampler=True)
    with torch.no_grad():
        source.net.weight.fill_(2.0)
        source.net.bias.fill_(3.0)
        source.resnet_token_resampler.weight.fill_(7.0)
        source.resnet_token_resampler.bias.fill_(9.0)
    full_state = source.state_dict()

    model = _build_model(with_resnet_token_resampler=True)
    result = model.load_state_dict(full_state, strict=True)

    assert torch.equal(
        model.resnet_token_resampler.weight,
        source.resnet_token_resampler.weight,
    )
    assert torch.equal(
        model.resnet_token_resampler.bias,
        source.resnet_token_resampler.bias,
    )
    assert torch.equal(model.net.weight, source.net.weight)
    assert result.missing_keys == []
    assert result.unexpected_keys == []


def test_load_non_strict_base_keeps_resampler_at_init_and_loads_net():
    # This mirrors the real initial consolidated-checkpoint load (model_loader uses strict=False).
    base_state = _build_model(with_phys_token_resampler=False).state_dict()

    model = _build_model()
    with torch.no_grad():
        model.phys_token_resampler.weight.fill_(5.0)
        model.phys_token_resampler.bias.fill_(6.0)

    result = model.load_state_dict(base_state, strict=False)

    # Non-strict load returns a populated _IncompatibleKeys (never None), so checkpointer resume
    # paths that read .missing_keys/.unexpected_keys do not crash. The absent PhysToken branch is
    # surfaced as missing rather than silently swallowed.
    assert result is not None
    assert "phys_token_resampler.weight" in result.missing_keys
    assert "phys_token_resampler.bias" in result.missing_keys
    assert torch.equal(model.net.weight, base_state["net.weight"])
    # The zero-start PhysToken branch is left at its pre-load initialization.
    assert torch.all(model.phys_token_resampler.weight == 5.0)
    assert torch.all(model.phys_token_resampler.bias == 6.0)


def test_load_non_strict_returns_incompatible_keys_not_none():
    # Regression for the resume path: the DDP checkpointer reads the return value's .missing_keys,
    # so a None return (the previous non-strict behavior) would raise AttributeError. A clean
    # non-strict load must report no missing/unexpected keys and must not return None.
    full_state = _build_model().state_dict()

    model = _build_model()
    result = model.load_state_dict(full_state, strict=False)

    assert result is not None
    assert result.missing_keys == []
    assert result.unexpected_keys == []


def test_load_surfaces_phys_keys_when_model_has_no_resampler():
    # A checkpoint carrying a PhysToken branch loaded into a model without one must surface those
    # keys as unexpected rather than silently dropping them.
    model = _build_model(with_phys_token_resampler=False)
    state = model.state_dict()
    state["phys_token_resampler.weight"] = torch.zeros(4, 4)
    state["phys_token_resampler.bias"] = torch.zeros(4)

    result = model.load_state_dict(state, strict=True)

    assert "phys_token_resampler.weight" in result.unexpected_keys
    assert "phys_token_resampler.bias" in result.unexpected_keys


def test_load_surfaces_resnet_keys_when_model_has_no_resampler():
    model = _build_model(with_phys_token_resampler=False)
    state = model.state_dict()
    state["resnet_token_resampler.weight"] = torch.zeros(4, 4)
    state["resnet_token_resampler.bias"] = torch.zeros(4)

    result = model.load_state_dict(state, strict=True)

    assert "resnet_token_resampler.weight" in result.unexpected_keys
    assert "resnet_token_resampler.bias" in result.unexpected_keys

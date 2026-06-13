from torch import nn

from cosmos_predict2._src.predict2.utils.optim_instantiate import get_base_optimizer


class DummyNetWithPhysTokenResampler(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.base = nn.Linear(4, 4)
        self.phys_token_resampler = nn.Linear(4, 4)


class DummyWrapperWithPhysTokenResampler(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Linear(4, 4)
        self.phys_token_resampler = nn.Linear(4, 4)


def test_phys_token_resampler_uses_separate_param_group():
    model = DummyNetWithPhysTokenResampler()

    optimizer = get_base_optimizer(model, lr=1e-3, weight_decay=0.01)

    assert len(optimizer.param_groups) == 2
    assert optimizer.param_groups[0]["lr"] == 1e-3
    assert optimizer.param_groups[1]["lr"] == 1e-3
    assert optimizer.param_groups[0]["weight_decay"] == 0.01
    assert optimizer.param_groups[1]["weight_decay"] == 0.01


def test_wrapper_phys_token_resampler_uses_separate_param_group():
    model = DummyWrapperWithPhysTokenResampler()

    optimizer = get_base_optimizer(model, lr=1e-3, weight_decay=0.01)

    assert len(optimizer.param_groups) == 2

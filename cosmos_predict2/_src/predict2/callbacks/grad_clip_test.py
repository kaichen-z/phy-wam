import pytest
import torch

from cosmos_predict2._src.predict2.callbacks.grad_clip import _MagnitudeRecord


def test_magnitude_record_stores_python_float_after_tensor_update():
    record = _MagnitudeRecord()

    record.update(torch.tensor(2.0))

    assert isinstance(record.state, float)
    assert record.get_stat() == pytest.approx(2.0)
    assert record.state == 0
    assert record.iter_count == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_magnitude_record_accepts_mixed_device_norms():
    record = _MagnitudeRecord()

    record.update(torch.tensor(1.0, device="cuda"))
    record.update(torch.tensor(3.0, device="cpu"))

    assert isinstance(record.state, float)
    assert record.get_stat() == pytest.approx(2.0)

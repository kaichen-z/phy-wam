import torch

from cosmos_predict2._src.predict2.utils.dtensor_helper import DTensorFastEmaModelUpdater


def test_dtensor_fast_ema_updater_accepts_regular_parameters():
    src_model = torch.nn.Linear(2, 2, bias=False)
    tgt_model = torch.nn.Linear(2, 2, bias=False)
    updater = DTensorFastEmaModelUpdater()

    with torch.no_grad():
        src_model.weight.fill_(2.0)
        tgt_model.weight.fill_(0.5)

    updater.copy_to(src_model, tgt_model)
    torch.testing.assert_close(tgt_model.weight, torch.full_like(tgt_model.weight, 2.0))

    with torch.no_grad():
        src_model.weight.fill_(4.0)
        tgt_model.weight.fill_(2.0)

    updater.update_average(src_model, tgt_model, beta=0.25)
    torch.testing.assert_close(tgt_model.weight, torch.full_like(tgt_model.weight, 3.5))


def test_dtensor_fast_ema_updater_cache_restore_accepts_regular_parameters():
    model = torch.nn.Linear(2, 2, bias=False)
    updater = DTensorFastEmaModelUpdater()

    with torch.no_grad():
        model.weight.fill_(1.0)

    updater.cache(model.parameters(), is_cpu=True)

    with torch.no_grad():
        model.weight.fill_(3.0)

    updater.restore(model.parameters())
    torch.testing.assert_close(model.weight, torch.full_like(model.weight, 1.0))

# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Online PhysToken inference data-preparation tests for video2world.

These tests cover the online PhysToken visual-provenance recovery and the data-batch wiring without
loading a real diffusion model. Heavy media I/O is mocked.
"""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image

from cosmos_predict2._src.predict2.inference import video2world


def test_read_raw_phys_input_image_uses_original_image(tmp_path):
    img_path = tmp_path / "frame.png"
    Image.fromarray(np.full((12, 20, 3), 128, dtype=np.uint8)).save(img_path)

    image = video2world.read_raw_phys_input_image(str(img_path), num_latent_conditional_frames=1)

    assert isinstance(image, Image.Image)
    # Original resolution preserved (no Cosmos resize on the raw PhysToken evidence).
    assert image.size == (20, 12)


def test_read_raw_phys_input_image_uses_conditional_clip_first_frame(monkeypatch):
    # 10 raw frames, each filled with its index; conditioning on the last clip means the PhysToken
    # input is that clip's first frame, not whole-video frame 0.
    num_total = 10
    raw_video = np.stack([np.full((8, 8, 3), t, dtype=np.uint8) for t in range(num_total)])
    monkeypatch.setattr(video2world.easy_io, "load", lambda path: (raw_video, {}))

    num_latent_conditional_frames = 2
    frames_to_extract = 4 * (num_latent_conditional_frames - 1) + 1  # 5
    expected_start = num_total - frames_to_extract  # 5

    image = video2world.read_raw_phys_input_image(
        "clip.mp4", num_latent_conditional_frames=num_latent_conditional_frames
    )

    assert np.asarray(image)[0, 0, 0] == expected_start
    assert np.asarray(image)[0, 0, 0] != 0  # explicitly not whole-video frame 0


def test_read_raw_phys_input_image_rejects_short_video(monkeypatch):
    raw_video = np.zeros((2, 8, 8, 3), dtype=np.uint8)
    monkeypatch.setattr(video2world.easy_io, "load", lambda path: (raw_video, {}))

    with pytest.raises(ValueError, match="needs at least"):
        video2world.read_raw_phys_input_image("clip.mp4", num_latent_conditional_frames=2)


def test_read_raw_phys_input_image_rejects_unsupported_extension():
    with pytest.raises(ValueError, match="recoverable raw visual provenance"):
        video2world.read_raw_phys_input_image("evidence.npy")


class _FakeTextEncoder:
    def compute_text_embeddings_online(self, data_batch, input_caption_key):  # noqa: ANN001
        return torch.zeros(1, 8, 16)


def _make_inference_stub(text_encoder=None):
    """Build a Video2WorldInference without running __init__/model loading."""
    inference = video2world.Video2WorldInference.__new__(video2world.Video2WorldInference)
    inference.batch_size = 1
    inference.neg_t5_embeddings = None
    inference.model = SimpleNamespace(text_encoder=text_encoder or _FakeTextEncoder())
    return inference


class _StopAfterDataBatch(RuntimeError):
    pass


def test_get_data_batch_input_adds_phys_input_image_from_pil(monkeypatch):
    monkeypatch.setattr(torch.Tensor, "cuda", lambda self, *a, **k: self, raising=False)
    inference = _make_inference_stub()
    video = torch.zeros(1, 3, 4, 16, 16, dtype=torch.uint8)
    phys_image = Image.fromarray(np.full((10, 14, 3), 64, dtype=np.uint8))

    data_batch = inference._get_data_batch_input(
        video=video,
        prompt="p",
        use_neg_prompt=False,
        t5_text_embeddings_path=None,
        phys_input_image=phys_image,
    )

    assert "phys_input_image" in data_batch
    assert data_batch["phys_input_image"].shape == (1, 3, 10, 14)
    # Raw uint8 evidence is left untouched (no float cast / resize at the inference boundary).
    assert data_batch["phys_input_image"].dtype == torch.uint8


def test_get_data_batch_input_without_phys_input_image_omits_field(monkeypatch):
    monkeypatch.setattr(torch.Tensor, "cuda", lambda self, *a, **k: self, raising=False)
    inference = _make_inference_stub()
    video = torch.zeros(1, 3, 4, 16, 16, dtype=torch.uint8)

    data_batch = inference._get_data_batch_input(
        video=video,
        prompt="p",
        use_neg_prompt=False,
        t5_text_embeddings_path=None,
        phys_input_image=None,
    )

    assert "phys_input_image" not in data_batch
    assert "phys_decoder_states_all_layers" not in data_batch


def test_generate_vid2world_accepts_tensor_input_for_phys_token():
    captured = {}
    inference = _make_inference_stub()
    inference.offload_text_encoder = False
    inference.offload_tokenizer = False
    inference.offload_diffusion_model = False
    inference.model = SimpleNamespace(
        text_encoder=_FakeTextEncoder(),
        config=SimpleNamespace(use_phys_token=True, state_t=1, use_lora=False),
        tokenizer=SimpleNamespace(get_pixel_num_frames=lambda state_t: 4),
    )

    def _capture_data_batch(**kwargs):  # noqa: ANN003
        captured["phys_input_image"] = kwargs["phys_input_image"]
        captured["video"] = kwargs["video"]
        raise _StopAfterDataBatch

    inference._get_data_batch_input = _capture_data_batch
    video_chunk = torch.zeros(1, 3, 4, 16, 16, dtype=torch.uint8)

    with pytest.raises(_StopAfterDataBatch):
        inference.generate_vid2world(
            prompt="p",
            input_path=video_chunk,
            resolution="16,16",
            num_video_frames=4,
            use_phys_token=True,
        )

    assert captured["video"] is video_chunk
    assert captured["phys_input_image"] is video_chunk


def test_generate_vid2world_uses_explicit_phys_input_image_for_tensor_input():
    captured = {}
    inference = _make_inference_stub()
    inference.offload_text_encoder = False
    inference.offload_tokenizer = False
    inference.offload_diffusion_model = False
    inference.model = SimpleNamespace(
        text_encoder=_FakeTextEncoder(),
        config=SimpleNamespace(use_phys_token=True, state_t=1, use_lora=False),
        tokenizer=SimpleNamespace(get_pixel_num_frames=lambda state_t: 4),
    )

    def _capture_data_batch(**kwargs):  # noqa: ANN003
        captured["phys_input_image"] = kwargs["phys_input_image"]
        captured["video"] = kwargs["video"]
        raise _StopAfterDataBatch

    inference._get_data_batch_input = _capture_data_batch
    video_chunk = torch.zeros(1, 3, 4, 16, 16, dtype=torch.uint8)
    raw_first_frame = Image.fromarray(np.full((10, 14, 3), 64, dtype=np.uint8))

    with pytest.raises(_StopAfterDataBatch):
        inference.generate_vid2world(
            prompt="p",
            input_path=video_chunk,
            resolution="16,16",
            num_video_frames=4,
            use_phys_token=True,
            phys_input_image=raw_first_frame,
        )

    assert captured["video"] is video_chunk
    assert captured["phys_input_image"] is raw_first_frame


def test_generate_vid2world_preserves_explicit_phys_input_image_for_resnet_token():
    captured = {}
    inference = _make_inference_stub()
    inference.offload_text_encoder = False
    inference.offload_tokenizer = False
    inference.offload_diffusion_model = False
    inference.model = SimpleNamespace(
        text_encoder=_FakeTextEncoder(),
        config=SimpleNamespace(use_phys_token=False, use_resnet_token=True, state_t=1, use_lora=False),
        tokenizer=SimpleNamespace(get_pixel_num_frames=lambda state_t: 4),
    )

    def _capture_data_batch(**kwargs):  # noqa: ANN003
        captured["phys_input_image"] = kwargs["phys_input_image"]
        captured["video"] = kwargs["video"]
        raise _StopAfterDataBatch

    inference._get_data_batch_input = _capture_data_batch
    video_chunk = torch.zeros(1, 3, 4, 16, 16, dtype=torch.uint8)
    raw_first_frame = Image.fromarray(np.full((10, 14, 3), 64, dtype=np.uint8))

    with pytest.raises(_StopAfterDataBatch):
        inference.generate_vid2world(
            prompt="p",
            input_path=video_chunk,
            resolution="16,16",
            num_video_frames=4,
            phys_input_image=raw_first_frame,
        )

    assert captured["video"] is video_chunk
    assert captured["phys_input_image"] is raw_first_frame

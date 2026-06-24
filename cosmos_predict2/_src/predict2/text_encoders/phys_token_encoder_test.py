# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the in-process online PhysToken encoder.

These tests mock the heavy PhysX-Omni / Qwen-VL model and processor so they run CPU-only and cover:
- prompt template loading
- deterministic generation call shape
- all-layer generated-span extraction contract
"""

import json
import sys
import types
from types import SimpleNamespace

import pytest
import torch
from PIL import Image

from cosmos_predict2._src.predict2.text_encoders.phys_token_encoder import (
    NUM_PHYS_DECODER_LAYERS,
    PhysTokenEncoder,
    PhysTokenEncoderConfig,
    Sam3ForegroundSegmenter,
)


def _make_encoder_without_model(tmp_path, prompt_text="describe the object"):
    """Construct a PhysTokenEncoder instance without loading the heavy model."""
    prompt_file = tmp_path / "prompt.txt"
    prompt_file.write_text(prompt_text, encoding="utf-8")
    config = PhysTokenEncoderConfig(prompt_path=str(prompt_file))

    encoder = PhysTokenEncoder.__new__(PhysTokenEncoder)
    encoder.config = config
    encoder.device = "cpu"
    encoder.prompt = prompt_file.read_text(encoding="utf-8")
    encoder.model = None
    encoder.processor = None
    encoder.foreground_segmenter = None
    return encoder


def test_config_defaults_point_at_vendored_physx_omni_resources():
    config = PhysTokenEncoderConfig()

    assert config.compute_online is True
    assert config.modelpath == "third_party/PhysX-Omni/pretrain"
    assert (
        config.prompt_path
        == "third_party/PhysX-Omni/dataset/example_64_finetune_rle.txt"
    )
    assert config.sam3_preprocess is True
    assert config.use_legacy_square_resize is False
    assert config.use_cache is None
    assert config.sam3_repo_path == "third_party/sam3"
    assert config.sam3_checkpoint_path == "third_party/sam3/checkpoints/sam3.pt"
    assert config.sam3_device is None
    assert config.sam3_text_prompt == "object"
    assert config.sam3_confidence_threshold == 0.3
    assert config.sam3_mask_selection == "union"
    assert config.sam3_background_color == (0, 0, 0)
    assert config.sam3_torch_dtype == "bfloat16"
    assert config.sam3_use_amp is True
    assert not hasattr(config, "sam3_fail_open")


def test_prompt_template_loaded_from_prompt_path(tmp_path):
    encoder = _make_encoder_without_model(tmp_path, prompt_text="custom phys prompt")

    assert encoder.prompt == "custom phys prompt"
    messages = encoder.build_messages("image-placeholder", encoder.prompt)
    assert messages[0]["content"][1]["text"] == "custom phys prompt"
    assert messages[0]["content"][0]["type"] == "image"


def test_normalize_sam3_text_prompts_reads_collated_manifest_json():
    prompt_groups = [["green bok choy"], ["wire basket", "basket"]]
    collated_value = [json.dumps(prompt_groups)]

    assert (
        PhysTokenEncoder._normalize_sam3_text_prompts(collated_value) == prompt_groups
    )


def test_normalize_sam3_confidence_threshold_reads_collated_scalar():
    assert PhysTokenEncoder._normalize_sam3_confidence_threshold(
        torch.tensor([0.2])
    ) == pytest.approx(0.2)


def test_extract_generated_all_layer_hidden_states_contract():
    """Drops the embedding layer, keeps 28 decoder layers, slices the generated span."""
    batch, full_seq_len, hidden_size = 1, 9, 4
    input_len = 5
    num_hidden_state_tensors = (
        NUM_PHYS_DECODER_LAYERS + 1
    )  # embedding layer + decoder layers
    hidden_states = tuple(
        torch.randn(batch, full_seq_len, hidden_size)
        for _ in range(num_hidden_state_tensors)
    )

    sequences = torch.arange(full_seq_len).unsqueeze(0)
    inputs = {
        "input_ids": torch.arange(input_len).unsqueeze(0),
        "attention_mask": torch.ones(1, input_len),
    }

    class _Model:
        def __call__(self, **kwargs):  # noqa: ANN003
            return SimpleNamespace(hidden_states=hidden_states)

    states = PhysTokenEncoder.extract_generated_all_layer_hidden_states(
        _Model(), inputs, sequences, input_len
    )

    assert states.shape == (
        NUM_PHYS_DECODER_LAYERS,
        full_seq_len - input_len,
        hidden_size,
    )
    # Layer 0 of the result must equal decoder layer 1 of the full hidden states (embedding dropped),
    # sliced to the generated span.
    assert torch.equal(states[0], hidden_states[1][0, input_len:, :])
    assert torch.equal(states[-1], hidden_states[-1][0, input_len:, :])


def test_extract_rejects_batch_greater_than_one():
    inputs = {"input_ids": torch.zeros(2, 3, dtype=torch.long)}
    sequences = torch.zeros(2, 5, dtype=torch.long)

    with pytest.raises(RuntimeError, match="batch_size=1"):
        PhysTokenEncoder._forward_full_sequence_hidden_states(
            object(), inputs, sequences, input_len=3
        )


def test_build_full_sequence_attention_mask_extends_generated_span():
    inputs = {"attention_mask": torch.ones(1, 5, dtype=torch.long)}
    sequences = torch.zeros(1, 8, dtype=torch.long)

    mask = PhysTokenEncoder.build_full_sequence_attention_mask(inputs, sequences)

    assert mask.shape == (1, 8)
    assert torch.equal(mask, torch.ones(1, 8, dtype=torch.long))


def test_compute_phys_decoder_states_online_deterministic_call_shape(
    tmp_path, monkeypatch
):
    """Mocks model + processor + qwen_vl_utils to assert the deterministic generation flow."""
    encoder = _make_encoder_without_model(tmp_path)
    encoder.config.use_cache = False

    input_len = 4
    generated_len = 3
    full_seq_len = input_len + generated_len
    hidden_size = 6
    num_hidden_state_tensors = NUM_PHYS_DECODER_LAYERS + 1

    captured = {}

    class _Processor:
        def apply_chat_template(
            self, messages, tokenize, add_generation_prompt
        ):  # noqa: ANN001
            captured["add_generation_prompt"] = add_generation_prompt
            captured["messages"] = messages
            return "chat-text"

        def __call__(
            self, text, images, videos, padding, return_tensors
        ):  # noqa: ANN001
            captured["processor_text"] = text
            inputs = SimpleNamespace(
                input_ids=torch.arange(input_len).unsqueeze(0),
                attention_mask=torch.ones(1, input_len, dtype=torch.long),
            )

            def _to(device):  # noqa: ANN001
                return {
                    "input_ids": inputs.input_ids,
                    "attention_mask": inputs.attention_mask,
                }

            # Mimic BatchFeature: attribute access + .to() + dict .get() used downstream.
            class _Inputs(dict):
                input_ids = inputs.input_ids

                def to(self, device):  # noqa: ANN001
                    return self

            obj = _Inputs(
                input_ids=inputs.input_ids, attention_mask=inputs.attention_mask
            )
            return obj

    full_hidden_states = tuple(
        torch.randn(1, full_seq_len, hidden_size)
        for _ in range(num_hidden_state_tensors)
    )

    class _Model:
        device = "cpu"

        def generate(self, **kwargs):  # noqa: ANN003
            captured["generate_kwargs"] = kwargs
            return SimpleNamespace(sequences=torch.arange(full_seq_len).unsqueeze(0))

        def __call__(self, **kwargs):  # noqa: ANN003
            captured["forward_kwargs"] = kwargs
            return SimpleNamespace(hidden_states=full_hidden_states)

    encoder.model = _Model()
    encoder.processor = _Processor()

    fake_qwen = types.ModuleType("qwen_vl_utils")
    fake_qwen.process_vision_info = lambda messages: (["image"], None)
    monkeypatch.setitem(sys.modules, "qwen_vl_utils", fake_qwen)

    states = encoder.compute_phys_decoder_states_online(
        torch.zeros(3, 8, 8, dtype=torch.uint8),
        sam3_text_prompts=[["green bok choy"], ["wire basket", "basket"]],
        sam3_confidence_threshold=0.2,
    )

    assert states.shape == (NUM_PHYS_DECODER_LAYERS, generated_len, hidden_size)
    # Deterministic generation policy: greedy decode, return dict, prompt template adds generation.
    assert captured["add_generation_prompt"] is True
    assert captured["generate_kwargs"]["do_sample"] is False
    assert captured["generate_kwargs"]["temperature"] == 0
    assert captured["generate_kwargs"]["return_dict_in_generate"] is True
    assert captured["generate_kwargs"]["max_length"] == encoder.config.max_length
    assert captured["generate_kwargs"]["use_cache"] is False
    # The forward pass requests all hidden states for generated-span extraction.
    assert captured["forward_kwargs"]["output_hidden_states"] is True
    assert captured["forward_kwargs"]["use_cache"] is False


def test_prepare_image_resizes_to_configured_size(tmp_path):
    encoder = _make_encoder_without_model(tmp_path)

    prepared = encoder._prepare_image(torch.zeros(3, 17, 23, dtype=torch.uint8))

    assert prepared.size == (encoder.config.image_size, encoder.config.image_size)
    assert prepared.mode == "RGB"


def test_prepare_image_extracts_first_frame_from_video_tensor(tmp_path):
    encoder = _make_encoder_without_model(tmp_path)
    video = torch.zeros(1, 3, 2, 7, 11, dtype=torch.uint8)
    video[:, :, 0] = 64
    video[:, :, 1] = 200

    prepared = encoder._prepare_image(video)

    assert prepared.size == (encoder.config.image_size, encoder.config.image_size)
    assert prepared.getpixel((0, 0)) == (64, 64, 64)


def test_prepare_image_applies_foreground_segmenter_before_resize(tmp_path):
    encoder = _make_encoder_without_model(tmp_path)
    encoder.config.image_size = 4

    class _ForegroundSegmenter:
        def __init__(self):
            self.seen_size = None
            self.seen_text_prompts = None
            self.seen_confidence_threshold = None

        def remove_background(
            self, image, text_prompts=None, confidence_threshold=None
        ):
            self.seen_size = image.size
            self.seen_text_prompts = text_prompts
            self.seen_confidence_threshold = confidence_threshold
            output = Image.new("RGB", image.size, (0, 0, 0))
            output.putpixel((0, 0), (255, 0, 0))
            return output

    encoder.foreground_segmenter = _ForegroundSegmenter()

    prepared = encoder._prepare_image(
        torch.ones(3, 2, 2, dtype=torch.uint8) * 255,
        sam3_text_prompts=[["green bok choy"], ["wire basket", "basket"]],
        sam3_confidence_threshold=0.2,
    )

    assert encoder.foreground_segmenter.seen_size == (2, 2)
    assert encoder.foreground_segmenter.seen_text_prompts == [
        ["green bok choy"],
        ["wire basket", "basket"],
    ]
    assert encoder.foreground_segmenter.seen_confidence_threshold == 0.2
    assert prepared.size == (4, 4)
    assert prepared.getpixel((0, 0)) == (255, 0, 0)
    legacy_tail_pixel = prepared.getpixel((3, 3))
    assert legacy_tail_pixel[0] < 32
    assert legacy_tail_pixel[1:] == (0, 0)


def test_prepare_image_centers_square_crop_on_foreground_bbox(tmp_path):
    encoder = _make_encoder_without_model(tmp_path)
    encoder.config.image_size = 4

    class _ForegroundSegmenter:
        background_color = (0, 0, 0)

        def remove_background(
            self, image, text_prompts=None, confidence_threshold=None
        ):
            output = Image.new("RGB", (12, 4), self.background_color)
            for x in range(4):
                for y in range(4):
                    output.putpixel((x, y), (255, 0, 0))
            return output

    encoder.foreground_segmenter = _ForegroundSegmenter()

    prepared = encoder._prepare_image(torch.ones(3, 4, 12, dtype=torch.uint8) * 255)

    assert prepared.size == (4, 4)
    assert prepared.getpixel((0, 0)) == (255, 0, 0)
    assert prepared.getpixel((3, 3)) == (255, 0, 0)


def test_prepare_image_legacy_square_resize_preserves_original_512_behavior(tmp_path):
    encoder = _make_encoder_without_model(tmp_path)
    encoder.config.image_size = 4
    encoder.config.use_legacy_square_resize = True

    class _ForegroundSegmenter:
        background_color = (0, 0, 0)

        def remove_background(
            self, image, text_prompts=None, confidence_threshold=None
        ):
            output = Image.new("RGB", (12, 4), self.background_color)
            for x in range(4):
                for y in range(4):
                    output.putpixel((x, y), (255, 0, 0))
            return output

    encoder.foreground_segmenter = _ForegroundSegmenter()

    prepared = encoder._prepare_image(torch.ones(3, 4, 12, dtype=torch.uint8) * 255)

    assert prepared.size == (4, 4)
    assert prepared.getpixel((0, 0)) == (255, 0, 0)
    legacy_tail_pixel = prepared.getpixel((3, 3))
    assert legacy_tail_pixel[0] < 32
    assert legacy_tail_pixel[1:] == (0, 0)


def test_sam3_foreground_segmenter_unions_masks_and_blacks_background():
    segmenter = Sam3ForegroundSegmenter.__new__(Sam3ForegroundSegmenter)
    segmenter.mask_selection = "union"
    segmenter.background_color = (0, 0, 0)

    image = Image.new("RGB", (2, 2), (10, 20, 30))
    masks = torch.tensor(
        [
            [[[True, False], [False, False]]],
            [[[False, False], [False, True]]],
        ]
    )

    output = segmenter._apply_masks(image, masks, scores=torch.tensor([0.8, 0.7]))

    assert output.getpixel((0, 0)) == (10, 20, 30)
    assert output.getpixel((1, 1)) == (10, 20, 30)
    assert output.getpixel((1, 0)) == (0, 0, 0)
    assert output.getpixel((0, 1)) == (0, 0, 0)


def test_sam3_foreground_segmenter_can_select_largest_mask():
    segmenter = Sam3ForegroundSegmenter.__new__(Sam3ForegroundSegmenter)
    segmenter.mask_selection = "largest"
    segmenter.background_color = (0, 0, 0)

    image = Image.new("RGB", (2, 2), (10, 20, 30))
    masks = torch.tensor(
        [
            [[True, False], [False, False]],
            [[False, True], [True, True]],
        ]
    )

    output = segmenter._apply_masks(image, masks, scores=None)

    assert output.getpixel((0, 0)) == (0, 0, 0)
    assert output.getpixel((1, 0)) == (10, 20, 30)
    assert output.getpixel((0, 1)) == (10, 20, 30)
    assert output.getpixel((1, 1)) == (10, 20, 30)


def test_sam3_foreground_segmenter_returns_none_on_empty_masks():
    """SAM3 ran but produced no masks: skip injection (no error, no raw-image fallback)."""
    segmenter = Sam3ForegroundSegmenter.__new__(Sam3ForegroundSegmenter)

    assert (
        segmenter._apply_masks(Image.new("RGB", (2, 2)), torch.empty(0, 2, 2), None)
        is None
    )


def test_sam3_foreground_segmenter_returns_none_on_all_false_mask():
    """A mask with no foreground pixels is still a no-mask outcome -> skip injection."""
    segmenter = Sam3ForegroundSegmenter.__new__(Sam3ForegroundSegmenter)
    segmenter.mask_selection = "union"
    segmenter.background_color = (0, 0, 0)

    empty_mask = torch.zeros(1, 2, 2, dtype=torch.bool)
    assert segmenter._apply_masks(Image.new("RGB", (2, 2)), empty_mask, None) is None


def test_sam3_foreground_segmenter_uses_first_masked_prompt_per_group_and_unions_masks():
    segmenter = Sam3ForegroundSegmenter.__new__(Sam3ForegroundSegmenter)
    segmenter.text_prompt = "object"
    segmenter.mask_selection = "union"
    segmenter.background_color = (0, 0, 0)

    class _NullContext:
        def __enter__(self):
            return None

        def __exit__(self, exc_type, exc_value, traceback):  # noqa: ANN001
            return False

    class _Processor:
        def __init__(self):
            self.prompts = []
            self.confidence_threshold = 0.5
            self.thresholds = []

        def set_confidence_threshold(self, confidence_threshold):  # noqa: ANN001
            self.thresholds.append(confidence_threshold)
            self.confidence_threshold = confidence_threshold

        def set_image(self, image):  # noqa: ANN001
            return {}

        def set_text_prompt(self, state, prompt):  # noqa: ANN001
            self.prompts.append(prompt)
            if prompt in {"green bok choy", "wire basket"}:
                return {"masks": torch.empty(0, 1, 2, 2), "scores": torch.empty(0)}
            if prompt == "bok choy":
                mask = torch.tensor([[[[True, False], [False, False]]]])
                return {"masks": mask, "scores": torch.tensor([0.9])}
            mask = torch.tensor([[[[False, False], [False, True]]]])
            return {"masks": mask, "scores": torch.tensor([0.8])}

    segmenter.context = _NullContext()
    segmenter.processor = _Processor()

    image = Image.new("RGB", (2, 2), (10, 20, 30))
    output = segmenter.remove_background(
        image,
        [["green bok choy", "bok choy"], ["wire basket", "basket"]],
        confidence_threshold=0.2,
    )

    assert segmenter.processor.prompts == [
        "green bok choy",
        "bok choy",
        "wire basket",
        "basket",
    ]
    assert segmenter.processor.thresholds == [0.2, 0.5]
    assert output.getpixel((0, 0)) == (10, 20, 30)
    assert output.getpixel((1, 1)) == (10, 20, 30)
    assert output.getpixel((1, 0)) == (0, 0, 0)
    assert output.getpixel((0, 1)) == (0, 0, 0)


class _NullContext:
    def __enter__(self):
        return None

    def __exit__(self, exc_type, exc_value, traceback):  # noqa: ANN001
        return False


def test_remove_background_returns_none_when_sam3_finds_no_mask():
    """SAM3 ran successfully but matched nothing: skip injection and restore the threshold."""
    segmenter = Sam3ForegroundSegmenter.__new__(Sam3ForegroundSegmenter)
    segmenter.text_prompt = "object"
    segmenter.mask_selection = "union"
    segmenter.background_color = (0, 0, 0)
    segmenter.context = _NullContext()

    class _Processor:
        def __init__(self):
            self.confidence_threshold = 0.5
            self.thresholds = []

        def set_confidence_threshold(self, confidence_threshold):  # noqa: ANN001
            self.thresholds.append(confidence_threshold)
            self.confidence_threshold = confidence_threshold

        def set_image(self, image):  # noqa: ANN001
            return {}

        def set_text_prompt(self, state, prompt):  # noqa: ANN001
            return {"masks": torch.empty(0, 1, 2, 2), "scores": torch.empty(0)}

    segmenter.processor = _Processor()

    result = segmenter.remove_background(
        Image.new("RGB", (2, 2), (10, 20, 30)),
        [["green bok choy"], ["wire basket"]],
        confidence_threshold=0.2,
    )

    assert result is None
    # The temporary confidence threshold is still restored on the no-mask path.
    assert segmenter.processor.thresholds == [0.2, 0.5]


def test_remove_background_propagates_sam3_system_fault():
    """A SAM3 runtime fault (e.g. OOM/API error) must propagate, not degrade to no-mask."""
    segmenter = Sam3ForegroundSegmenter.__new__(Sam3ForegroundSegmenter)
    segmenter.text_prompt = "object"
    segmenter.mask_selection = "union"
    segmenter.background_color = (0, 0, 0)
    segmenter.context = _NullContext()

    class _FaultyProcessor:
        def __init__(self):
            self.confidence_threshold = 0.5
            self.thresholds = []

        def set_confidence_threshold(self, confidence_threshold):  # noqa: ANN001
            self.thresholds.append(confidence_threshold)
            self.confidence_threshold = confidence_threshold

        def set_image(self, image):  # noqa: ANN001
            raise RuntimeError("CUDA out of memory")

    segmenter.processor = _FaultyProcessor()

    with pytest.raises(RuntimeError, match="out of memory"):
        segmenter.remove_background(
            Image.new("RGB", (2, 2), (10, 20, 30)),
            [["green bok choy"]],
            confidence_threshold=0.2,
        )
    # Even when the fault propagates, the confidence threshold is restored.
    assert segmenter.processor.thresholds == [0.2, 0.5]


def test_prepare_image_returns_none_when_segmenter_skips(tmp_path):
    """When SAM3 finds no usable mask, _prepare_image propagates the skip sentinel."""
    encoder = _make_encoder_without_model(tmp_path)

    class _SkippingSegmenter:
        def remove_background(
            self, image, text_prompts=None, confidence_threshold=None
        ):
            return None

    encoder.foreground_segmenter = _SkippingSegmenter()

    assert encoder._prepare_image(torch.zeros(3, 8, 8, dtype=torch.uint8)) is None


def test_compute_phys_decoder_states_online_returns_none_when_segmenter_skips(tmp_path):
    """No usable mask -> return None before invoking the PhysX-Omni model at all."""
    encoder = _make_encoder_without_model(tmp_path)

    class _SkippingSegmenter:
        def remove_background(
            self, image, text_prompts=None, confidence_threshold=None
        ):
            return None

    encoder.foreground_segmenter = _SkippingSegmenter()

    class _ExplodingModel:
        device = "cpu"

        def generate(self, **kwargs):  # noqa: ANN003
            raise AssertionError("model.generate must not run when SAM3 skips the sample")

    encoder.model = _ExplodingModel()
    encoder.processor = object()

    fake_qwen = types.ModuleType("qwen_vl_utils")
    fake_qwen.process_vision_info = lambda messages: (["image"], None)
    sys.modules["qwen_vl_utils"] = fake_qwen
    try:
        assert (
            encoder.compute_phys_decoder_states_online(
                torch.zeros(3, 8, 8, dtype=torch.uint8)
            )
            is None
        )
    finally:
        del sys.modules["qwen_vl_utils"]


def test_sam3_pkg_resources_shim_is_available_for_vendored_repo(monkeypatch):
    monkeypatch.delitem(sys.modules, "pkg_resources", raising=False)

    Sam3ForegroundSegmenter._ensure_pkg_resources_for_sam3()

    import pkg_resources

    assert hasattr(pkg_resources, "resource_filename")

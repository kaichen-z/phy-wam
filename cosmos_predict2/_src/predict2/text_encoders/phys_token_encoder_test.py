# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the in-process online PhysToken encoder.

These tests mock the heavy PhysX-Omni / Qwen-VL model and processor so they run CPU-only and cover:
- prompt template loading
- deterministic generation call shape
- all-layer generated-span extraction contract
"""

import sys
import types
from types import SimpleNamespace

import pytest
import torch

from cosmos_predict2._src.predict2.text_encoders.phys_token_encoder import (
    NUM_PHYS_DECODER_LAYERS,
    PhysTokenEncoder,
    PhysTokenEncoderConfig,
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
    return encoder


def test_config_defaults_point_at_vendored_physx_omni_resources():
    config = PhysTokenEncoderConfig()

    assert config.compute_online is True
    assert config.modelpath == "third_party/PhysX-Omni/pretrain"
    assert config.prompt_path == "third_party/PhysX-Omni/dataset/example_64_finetune_rle.txt"


def test_prompt_template_loaded_from_prompt_path(tmp_path):
    encoder = _make_encoder_without_model(tmp_path, prompt_text="custom phys prompt")

    assert encoder.prompt == "custom phys prompt"
    messages = encoder.build_messages("image-placeholder", encoder.prompt)
    assert messages[0]["content"][1]["text"] == "custom phys prompt"
    assert messages[0]["content"][0]["type"] == "image"


def test_extract_generated_all_layer_hidden_states_contract():
    """Drops the embedding layer, keeps 28 decoder layers, slices the generated span."""
    batch, full_seq_len, hidden_size = 1, 9, 4
    input_len = 5
    num_hidden_state_tensors = NUM_PHYS_DECODER_LAYERS + 1  # embedding layer + decoder layers
    hidden_states = tuple(
        torch.randn(batch, full_seq_len, hidden_size) for _ in range(num_hidden_state_tensors)
    )

    sequences = torch.arange(full_seq_len).unsqueeze(0)
    inputs = {"input_ids": torch.arange(input_len).unsqueeze(0), "attention_mask": torch.ones(1, input_len)}

    class _Model:
        def __call__(self, **kwargs):  # noqa: ANN003
            return SimpleNamespace(hidden_states=hidden_states)

    states = PhysTokenEncoder.extract_generated_all_layer_hidden_states(
        _Model(), inputs, sequences, input_len
    )

    assert states.shape == (NUM_PHYS_DECODER_LAYERS, full_seq_len - input_len, hidden_size)
    # Layer 0 of the result must equal decoder layer 1 of the full hidden states (embedding dropped),
    # sliced to the generated span.
    assert torch.equal(states[0], hidden_states[1][0, input_len:, :])
    assert torch.equal(states[-1], hidden_states[-1][0, input_len:, :])


def test_extract_rejects_batch_greater_than_one():
    inputs = {"input_ids": torch.zeros(2, 3, dtype=torch.long)}
    sequences = torch.zeros(2, 5, dtype=torch.long)

    with pytest.raises(RuntimeError, match="batch_size=1"):
        PhysTokenEncoder._forward_full_sequence_hidden_states(object(), inputs, sequences, input_len=3)


def test_build_full_sequence_attention_mask_extends_generated_span():
    inputs = {"attention_mask": torch.ones(1, 5, dtype=torch.long)}
    sequences = torch.zeros(1, 8, dtype=torch.long)

    mask = PhysTokenEncoder.build_full_sequence_attention_mask(inputs, sequences)

    assert mask.shape == (1, 8)
    assert torch.equal(mask, torch.ones(1, 8, dtype=torch.long))


def test_compute_phys_decoder_states_online_deterministic_call_shape(tmp_path, monkeypatch):
    """Mocks model + processor + qwen_vl_utils to assert the deterministic generation flow."""
    encoder = _make_encoder_without_model(tmp_path)

    input_len = 4
    generated_len = 3
    full_seq_len = input_len + generated_len
    hidden_size = 6
    num_hidden_state_tensors = NUM_PHYS_DECODER_LAYERS + 1

    captured = {}

    class _Processor:
        def apply_chat_template(self, messages, tokenize, add_generation_prompt):  # noqa: ANN001
            captured["add_generation_prompt"] = add_generation_prompt
            captured["messages"] = messages
            return "chat-text"

        def __call__(self, text, images, videos, padding, return_tensors):  # noqa: ANN001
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

            obj = _Inputs(input_ids=inputs.input_ids, attention_mask=inputs.attention_mask)
            return obj

    full_hidden_states = tuple(
        torch.randn(1, full_seq_len, hidden_size) for _ in range(num_hidden_state_tensors)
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

    states = encoder.compute_phys_decoder_states_online(torch.zeros(3, 8, 8, dtype=torch.uint8))

    assert states.shape == (NUM_PHYS_DECODER_LAYERS, generated_len, hidden_size)
    # Deterministic generation policy: greedy decode, return dict, prompt template adds generation.
    assert captured["add_generation_prompt"] is True
    assert captured["generate_kwargs"]["do_sample"] is False
    assert captured["generate_kwargs"]["temperature"] == 0
    assert captured["generate_kwargs"]["return_dict_in_generate"] is True
    assert captured["generate_kwargs"]["max_length"] == encoder.config.max_length
    # The forward pass requests all hidden states for generated-span extraction.
    assert captured["forward_kwargs"]["output_hidden_states"] is True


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

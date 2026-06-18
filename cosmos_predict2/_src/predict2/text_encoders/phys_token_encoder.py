# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""In-process online PhysToken encoder.

This is the online counterpart of the offline ``scripts/cache_phys_tokens.py`` flow. It owns a
frozen PhysX-Omni / Qwen2.5-VL model and reproduces the cache script's PhysToken semantics exactly:
same model family, same ``basic_info`` prompt template, same deterministic generation policy, and
the same generated-span all-layer decoder states ``(num_decoder_layers, T_gen, hidden_size)``.

The encoder is attached to the diffusion wrapper model like ``text_encoder`` and stays frozen,
wrapper-owned, and outside FSDP/checkpoint management.
"""

from __future__ import annotations

from pathlib import Path

import attrs
import torch
from PIL import Image

from cosmos_predict2._src.imaginaire.flags import SMOKE
from cosmos_predict2._src.imaginaire.utils import log

# Qwen2.5-VL-7B exposes ``num_hidden_layers + 1`` hidden-state tensors (embedding layer at index 0
# followed by one entry per decoder layer). Dropping the embedding layer leaves 28 decoder layers,
# matching the PhysToken resampler's expected leading dimension.
NUM_PHYS_DECODER_LAYERS = 28


@attrs.define(slots=False)
class PhysTokenEncoderConfig:
    """Config for the in-process online PhysToken encoder.

    Mirrors ``TextEncoderConfig`` in lifecycle shape (``compute_online`` gate plus model resources)
    but not in semantics: this drives PhysX-Omni image-conditioned generation rather than Reason1
    caption encoding.
    """

    compute_online: bool = True
    modelpath: str = "third_party/PhysX-Omni/pretrain"
    prompt_path: str = "third_party/PhysX-Omni/dataset/example_64_finetune_rle.txt"
    image_size: int = 512
    max_length: int = 32768
    torch_dtype: str = "bfloat16"
    attn_implementation: str = "flash_attention_2"


class PhysTokenEncoder:
    def __init__(self, config: PhysTokenEncoderConfig, device: str = "cuda"):
        self.config = config
        self.device = device
        self.prompt = Path(config.prompt_path).read_text(encoding="utf-8")

        if SMOKE:
            # Smoke mode skips the expensive PhysX-Omni / Qwen-VL load, mirroring TextEncoder.
            self.model = None
            self.processor = None
            return

        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

        torch_dtype = {
            "float32": torch.float32,
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
        }[config.torch_dtype]

        log.info(f"Instantiating online PhysToken encoder from {config.modelpath} ...")
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            config.modelpath,
            torch_dtype=torch_dtype,
            attn_implementation=config.attn_implementation,
        ).to(device)
        self.model.eval()
        self.model.requires_grad_(False)
        self.processor = AutoProcessor.from_pretrained(config.modelpath)
        log.info("Online PhysToken encoder instantiated")

    # ------------------------------------------------------------------ #
    # Generated-span extraction (ported from scripts/cache_phys_tokens.py)
    # ------------------------------------------------------------------ #
    @staticmethod
    def build_full_sequence_attention_mask(inputs, sequences: torch.Tensor) -> torch.Tensor:
        attention_mask = inputs.get("attention_mask")
        if attention_mask is None:
            return torch.ones(sequences.shape, dtype=torch.long, device=sequences.device)
        attention_mask = attention_mask.to(device=sequences.device)
        if attention_mask.shape[0] != sequences.shape[0]:
            raise RuntimeError(
                "PhysToken attention mask batch mismatch: "
                f"attention_mask has batch={attention_mask.shape[0]}, sequences has batch={sequences.shape[0]}"
            )
        if attention_mask.shape[1] > sequences.shape[1]:
            raise RuntimeError(
                "PhysToken attention mask length exceeds full sequence length: "
                f"attention_mask has length={attention_mask.shape[1]}, sequences has length={sequences.shape[1]}"
            )
        generated_len = sequences.shape[1] - attention_mask.shape[1]
        if generated_len == 0:
            return attention_mask
        generated_mask = torch.ones(
            (attention_mask.shape[0], generated_len),
            dtype=attention_mask.dtype,
            device=attention_mask.device,
        )
        return torch.cat([attention_mask, generated_mask], dim=1)

    @classmethod
    def _forward_full_sequence_hidden_states(cls, model, inputs, sequences: torch.Tensor, input_len: int):
        """Single full-sequence forward pass returning ``outputs.hidden_states``.

        ``outputs.hidden_states`` is a tuple of length ``num_hidden_layers + 1``: the embedding-layer
        output at index 0 followed by one entry per decoder layer, each shaped
        ``(batch, full_seq_len, hidden_size)``.
        """
        # The GR1 PhysToken path keeps variable-length sequences unpadded and uses batch_size=1.
        if sequences.shape[0] != 1:
            raise RuntimeError(f"PhysToken encoder expects batch_size=1, got {sequences.shape[0]}")
        if input_len > sequences.shape[1]:
            raise RuntimeError(
                "PhysToken input length exceeds full sequence length: "
                f"input_len={input_len}, sequences length={sequences.shape[1]}"
            )

        sequences = sequences.to(device=inputs["input_ids"].device)
        forward_inputs = dict(inputs)
        forward_inputs["input_ids"] = sequences
        forward_inputs["attention_mask"] = cls.build_full_sequence_attention_mask(inputs, sequences)
        with torch.inference_mode():
            outputs = model(**forward_inputs, output_hidden_states=True, return_dict=True)
        return outputs.hidden_states

    @classmethod
    def extract_generated_all_layer_hidden_states(
        cls, model, inputs, sequences: torch.Tensor, input_len: int
    ) -> torch.Tensor:
        """Generated-span hidden states stacked over all decoder layers.

        Returns a tensor shaped ``(num_decoder_layers, T_gen, hidden_size)``. The embedding-layer
        output (``hidden_states[0]``) is intentionally excluded, so for Qwen2.5-VL-7B the leading
        dimension is 28.
        """
        hidden_states = cls._forward_full_sequence_hidden_states(model, inputs, sequences, input_len)
        # Drop the embedding layer at index 0, keep the per-decoder-layer outputs, then slice the
        # generated span. Stack on a new leading layer dimension.
        decoder_layer_states = hidden_states[1:]
        return torch.stack(decoder_layer_states, dim=0)[:, 0, input_len:, :]

    @staticmethod
    def build_messages(image, prompt: str):
        return [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": prompt},
                ],
            }
        ]

    # ------------------------------------------------------------------ #
    # Online entry point
    # ------------------------------------------------------------------ #
    def _prepare_image(self, image) -> Image.Image:
        """Match the cache script's ``load_first_frame`` post-read processing.

        Accepts a PIL image, an image tensor, or a video/chunk tensor whose first frame should be
        used as the PhysToken evidence. Returns a 512x512 LANCZOS-resized RGB PIL image, exactly as
        the offline cache produced.
        """
        if isinstance(image, Image.Image):
            pil_image = image
        elif isinstance(image, torch.Tensor):
            array = image.detach().cpu()
            if array.ndim == 5:
                if array.shape[0] != 1:
                    raise RuntimeError(
                        "PhysToken encoder expects batched video/image tensors to have batch_size=1, "
                        f"got shape {tuple(image.shape)}"
                    )
                array = array[0]
            if array.ndim == 4:
                if array.shape[0] == 1:
                    # Batched image tensor: [1, C, H, W]
                    array = array[0]
                elif array.shape[0] in (1, 3) and array.shape[-1] not in (1, 3):
                    # Channel-first video tensor: [C, T, H, W] -> first frame [C, H, W]
                    array = array[:, 0]
                elif array.shape[1] in (1, 3):
                    # Frame-first video tensor: [T, C, H, W] -> first frame [C, H, W]
                    array = array[0]
                elif array.shape[-1] in (1, 3):
                    # Frame-first HWC video tensor: [T, H, W, C] -> first frame [H, W, C]
                    array = array[0]
                else:
                    raise RuntimeError(
                        "PhysToken encoder expects a batched image tensor or a video tensor whose "
                        f"channel dimension can be identified, got shape {tuple(image.shape)}"
                    )
            if array.ndim != 3:
                raise RuntimeError(
                    "PhysToken encoder expects an image tensor or a video tensor whose first frame "
                    f"can be extracted, got shape {tuple(image.shape)}"
                )
            # Move channel-first tensors to H,W,C for PIL.
            if array.shape[0] in (1, 3) and array.shape[-1] not in (1, 3):
                array = array.permute(1, 2, 0)
            if torch.is_floating_point(array):
                array = (array.clamp(0, 1) * 255.0) if array.max() <= 1.0 else array.clamp(0, 255)
                array = array.to(torch.uint8)
            else:
                array = array.to(torch.uint8)
            pil_image = Image.fromarray(array.numpy())
        else:
            raise RuntimeError(f"Unsupported PhysToken image type: {type(image)}")

        size = self.config.image_size
        return pil_image.resize((size, size), Image.LANCZOS).convert("RGB")

    def compute_phys_decoder_states_online(self, image) -> torch.Tensor:
        """Compute generated-span all-layer decoder states for one raw first frame.

        Returns ``(num_decoder_layers, T_gen, hidden_size)``, matching the offline cache tensor
        consumed by the PhysToken resampler. ``image`` is the raw first frame of the sampled window
        (PIL image or image tensor); it is resized to the PhysX-Omni input size internally.
        """
        assert self.model is not None and self.processor is not None, "PhysToken encoder is not initialized"
        from qwen_vl_utils import process_vision_info

        prepared_image = self._prepare_image(image)
        messages = self.build_messages(prepared_image, self.prompt)
        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        image_inputs, video_inputs = process_vision_info(messages)
        inputs = self.processor(
            text=[text],
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt",
        ).to(self.model.device)
        input_len = inputs.input_ids.shape[1]
        with torch.inference_mode():
            outputs = self.model.generate(
                **inputs,
                do_sample=False,
                temperature=0,
                max_length=self.config.max_length,
                return_dict_in_generate=True,
            )
        generated_len = outputs.sequences.shape[1] - input_len
        decoder_states_all_layers = self.extract_generated_all_layer_hidden_states(
            self.model,
            inputs,
            outputs.sequences,
            input_len,
        )
        if decoder_states_all_layers.shape[1] != generated_len:
            raise RuntimeError(
                "PhysToken online shape mismatch: "
                f"decoder_states_all_layers has T_gen={decoder_states_all_layers.shape[1]}, "
                f"generated span has T_gen={generated_len}"
            )
        return decoder_states_all_layers

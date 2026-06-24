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

from contextlib import nullcontext
import json
from pathlib import Path
import sys

import attrs
import torch
from PIL import Image, ImageChops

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
    use_legacy_square_resize: bool = False
    max_length: int = 32768
    torch_dtype: str = "bfloat16"
    attn_implementation: str = "flash_attention_2"
    use_cache: bool | None = None
    sam3_preprocess: bool = True
    sam3_repo_path: str = "third_party/sam3"
    sam3_checkpoint_path: str | None = "third_party/sam3/checkpoints/sam3.pt"
    sam3_load_from_hf: bool = True
    sam3_device: str | None = None
    # Fallback text prompt used only when a caller does not pass sample-specific prompt groups.
    # GR1 prompt parsing lives in scripts/precompute_gr1_sam3_first_frame_masks.py and is not part
    # of the online training/inference path.
    sam3_text_prompt: str = "object"
    sam3_confidence_threshold: float = 0.3
    sam3_mask_selection: str = "union"
    sam3_background_color: tuple[int, int, int] = (0, 0, 0)
    sam3_torch_dtype: str = "bfloat16"
    sam3_use_amp: bool = True


class Sam3ForegroundSegmenter:
    """Online SAM3 image segmenter that removes background before PhysX-Omni encoding.

    The segmenter distinguishes a normal data outcome from a system fault (ADR 0003). When SAM3
    runs successfully but returns no usable foreground mask, ``remove_background`` returns ``None``
    so the caller can skip PhysToken injection (pure Reason1) instead of fabricating inputs. When
    SAM3 itself faults at runtime (missing weights, OOM, API errors), the exception propagates so
    the run errors instead of silently degrading to no-mask semantics.
    """

    VALID_MASK_SELECTIONS = {"union", "largest", "highest_score"}

    def __init__(self, config: PhysTokenEncoderConfig, device: str):
        if config.sam3_mask_selection not in self.VALID_MASK_SELECTIONS:
            raise ValueError(
                "Unsupported sam3_mask_selection="
                f"{config.sam3_mask_selection!r}; expected one of {sorted(self.VALID_MASK_SELECTIONS)}"
            )

        self.device = device
        self.text_prompt = config.sam3_text_prompt
        self.mask_selection = config.sam3_mask_selection
        self.background_color = tuple(config.sam3_background_color)
        self.torch_dtype = {
            "float32": torch.float32,
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
        }[config.sam3_torch_dtype]
        self.context = (
            torch.amp.autocast("cuda", dtype=self.torch_dtype)
            if config.sam3_use_amp and str(device).startswith("cuda")
            else nullcontext()
        )

        repo_path = Path(config.sam3_repo_path)
        if not repo_path.exists():
            raise RuntimeError(
                f"SAM3 preprocessing is enabled, but sam3_repo_path does not exist: {repo_path}. "
                "Prepare the official SAM3 repo under third_party/sam3 first."
            )
        repo_path_str = str(repo_path.resolve())
        if repo_path_str not in sys.path:
            sys.path.insert(0, repo_path_str)
        self._ensure_pkg_resources_for_sam3()

        try:
            from sam3.model.sam3_image_processor import Sam3Processor
            from sam3.model_builder import build_sam3_image_model
        except Exception as exc:
            raise RuntimeError(
                "Failed to import SAM3 from third_party/sam3. Run scripts/prepare_sam3.sh "
                "inside the cosmos container to install SAM3 dependencies."
            ) from exc

        checkpoint_path = self._resolve_checkpoint_path(config)
        log.info(
            "Instantiating SAM3 foreground preprocessor "
            f"from {config.sam3_repo_path} with checkpoint={checkpoint_path or 'Hugging Face cache'} ..."
        )
        try:
            model = build_sam3_image_model(
                device=device,
                checkpoint_path=checkpoint_path,
                load_from_HF=checkpoint_path is None and config.sam3_load_from_hf,
            )
            self.processor = Sam3Processor(
                model,
                device=device,
                confidence_threshold=config.sam3_confidence_threshold,
            )
        except Exception as exc:
            raise RuntimeError(
                "Failed to initialize SAM3 foreground preprocessor. If the checkpoint is not "
                "present locally, request access to facebook/sam3 on Hugging Face, authenticate "
                "inside the cosmos container, then run scripts/prepare_sam3.sh."
            ) from exc
        log.info("SAM3 foreground preprocessor instantiated")

    @staticmethod
    def _resolve_checkpoint_path(config: PhysTokenEncoderConfig) -> str | None:
        if not config.sam3_checkpoint_path:
            return None
        checkpoint_path = Path(config.sam3_checkpoint_path)
        if checkpoint_path.exists():
            return str(checkpoint_path)
        if config.sam3_load_from_hf:
            log.warning(
                f"SAM3 checkpoint {checkpoint_path} does not exist; falling back to Hugging Face cache."
            )
            return None
        raise RuntimeError(
            f"SAM3 checkpoint does not exist: {checkpoint_path}. "
            "Either place sam3.pt there or set sam3_load_from_hf=True."
        )

    @staticmethod
    def _ensure_pkg_resources_for_sam3() -> None:
        try:
            import pkg_resources  # noqa: F401

            return
        except ModuleNotFoundError:
            pass

        import importlib.resources
        import types

        pkg_resources_shim = types.ModuleType("pkg_resources")

        def resource_filename(package: str, resource: str) -> str:
            return str(importlib.resources.files(package).joinpath(resource))

        pkg_resources_shim.resource_filename = resource_filename
        sys.modules["pkg_resources"] = pkg_resources_shim

    def remove_background(
        self,
        image: Image.Image,
        text_prompts=None,
        confidence_threshold: float | None = None,
    ) -> Image.Image | None:
        """Run SAM3 and composite the foreground over a flat background.

        Returns the background-removed image, or ``None`` when SAM3 ran successfully but produced
        no usable foreground mask (the no-mask outcome: the caller should skip PhysToken injection).
        Runtime SAM3 faults (OOM, API errors, malformed output) propagate as exceptions so the run
        errors instead of silently degrading to no-mask semantics.
        """
        prompt_groups = self._normalize_text_prompt_groups(text_prompts)
        previous_confidence_threshold = self._set_confidence_threshold(
            confidence_threshold
        )
        try:
            with self.context:
                state = self.processor.set_image(image)
                mask_outputs = []
                score_outputs = []
                for prompt_group in prompt_groups:
                    for prompt in prompt_group:
                        output = self.processor.set_text_prompt(
                            state=state, prompt=prompt
                        )
                        masks = output.get("masks")
                        scores = output.get("scores")
                        if masks is not None and masks.numel() > 0:
                            mask_outputs.append(masks)
                            if scores is not None and scores.numel() > 0:
                                score_outputs.append(scores)
                            break
            masks = torch.cat(mask_outputs, dim=0) if mask_outputs else None
            scores = torch.cat(score_outputs, dim=0) if score_outputs else None
        finally:
            self._restore_confidence_threshold(previous_confidence_threshold)
        return self._apply_masks(image, masks, scores)

    def _set_confidence_threshold(
        self, confidence_threshold: float | None
    ) -> float | None:
        if confidence_threshold is None:
            return None
        previous_confidence_threshold = getattr(
            self.processor, "confidence_threshold", None
        )
        if hasattr(self.processor, "set_confidence_threshold"):
            self.processor.set_confidence_threshold(float(confidence_threshold))
        else:
            self.processor.confidence_threshold = float(confidence_threshold)
        return previous_confidence_threshold

    def _restore_confidence_threshold(
        self, previous_confidence_threshold: float | None
    ) -> None:
        if previous_confidence_threshold is None:
            return
        if hasattr(self.processor, "set_confidence_threshold"):
            self.processor.set_confidence_threshold(previous_confidence_threshold)
        else:
            self.processor.confidence_threshold = previous_confidence_threshold

    def _normalize_text_prompt_groups(self, text_prompts) -> list[list[str]]:
        if text_prompts is None:
            text_prompts = self.text_prompt
        if isinstance(text_prompts, str):
            return (
                [[text_prompts.strip()]]
                if text_prompts.strip()
                else [[self.text_prompt]]
            )

        prompt_groups = []
        for item in text_prompts:
            if isinstance(item, str):
                group = [item]
            else:
                group = list(item)
            group = [prompt.strip() for prompt in group if prompt and prompt.strip()]
            if group:
                prompt_groups.append(group)
        return prompt_groups or [[self.text_prompt]]

    def _handle_no_usable_mask(self, reason: str) -> None:
        """No-mask outcome: SAM3 ran but produced nothing usable, so signal a skip.

        Returns ``None`` (the skip sentinel) rather than raising or returning the raw image, so the
        caller falls back to pure Reason1 conditioning instead of fabricating PhysToken inputs.
        """
        log.info(f"{reason}; skipping PhysToken injection for this sample.")
        return None

    def _apply_masks(
        self,
        image: Image.Image,
        masks: torch.Tensor | None,
        scores: torch.Tensor | None,
    ) -> Image.Image | None:
        if masks is None or masks.numel() == 0:
            return self._handle_no_usable_mask("SAM3 returned no foreground masks")

        masks = masks.detach().cpu()
        if masks.ndim == 4 and masks.shape[1] == 1:
            masks = masks[:, 0]
        if masks.ndim != 3:
            raise RuntimeError(
                f"SAM3 masks must have shape [N, H, W] or [N, 1, H, W], got {tuple(masks.shape)}"
            )

        masks = masks.to(dtype=torch.bool)
        if self.mask_selection == "union":
            selected_mask = masks.any(dim=0)
        elif self.mask_selection == "largest":
            areas = masks.flatten(1).sum(dim=1)
            selected_mask = masks[int(torch.argmax(areas).item())]
        elif self.mask_selection == "highest_score":
            if scores is None or scores.numel() == 0:
                raise RuntimeError(
                    "SAM3 mask_selection='highest_score' requires non-empty scores."
                )
            selected_mask = masks[int(torch.argmax(scores.detach().cpu()).item())]
        else:
            raise AssertionError(
                f"Unhandled SAM3 mask selection: {self.mask_selection}"
            )

        if not bool(selected_mask.any()):
            return self._handle_no_usable_mask("SAM3 foreground mask is empty")

        mask_image = Image.fromarray(
            (selected_mask.numpy().astype("uint8")) * 255, mode="L"
        )
        if mask_image.size != image.size:
            mask_image = mask_image.resize(image.size, Image.NEAREST)
        background = Image.new("RGB", image.size, self.background_color)
        return Image.composite(image.convert("RGB"), background, mask_image)


class PhysTokenEncoder:
    def __init__(self, config: PhysTokenEncoderConfig, device: str = "cuda"):
        self.config = config
        self.device = device
        self.prompt = Path(config.prompt_path).read_text(encoding="utf-8")

        if SMOKE:
            # Smoke mode skips the expensive PhysX-Omni / Qwen-VL load, mirroring TextEncoder.
            self.model = None
            self.processor = None
            self.foreground_segmenter = None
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
        if config.use_cache is not None:
            self.model.config.use_cache = config.use_cache
            if getattr(self.model, "generation_config", None) is not None:
                self.model.generation_config.use_cache = config.use_cache
        self.processor = AutoProcessor.from_pretrained(config.modelpath)
        sam3_device = config.sam3_device or device
        self.foreground_segmenter = (
            Sam3ForegroundSegmenter(config, device=sam3_device)
            if config.sam3_preprocess
            else None
        )
        log.info("Online PhysToken encoder instantiated")

    # ------------------------------------------------------------------ #
    # Generated-span extraction (ported from scripts/cache_phys_tokens.py)
    # ------------------------------------------------------------------ #
    @staticmethod
    def build_full_sequence_attention_mask(
        inputs, sequences: torch.Tensor
    ) -> torch.Tensor:
        attention_mask = inputs.get("attention_mask")
        if attention_mask is None:
            return torch.ones(
                sequences.shape, dtype=torch.long, device=sequences.device
            )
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
    def _forward_full_sequence_hidden_states(
        cls,
        model,
        inputs,
        sequences: torch.Tensor,
        input_len: int,
        use_cache: bool | None = None,
    ):
        """Single full-sequence forward pass returning ``outputs.hidden_states``.

        ``outputs.hidden_states`` is a tuple of length ``num_hidden_layers + 1``: the embedding-layer
        output at index 0 followed by one entry per decoder layer, each shaped
        ``(batch, full_seq_len, hidden_size)``.
        """
        # The GR1 PhysToken path keeps variable-length sequences unpadded and uses batch_size=1.
        if sequences.shape[0] != 1:
            raise RuntimeError(
                f"PhysToken encoder expects batch_size=1, got {sequences.shape[0]}"
            )
        if input_len > sequences.shape[1]:
            raise RuntimeError(
                "PhysToken input length exceeds full sequence length: "
                f"input_len={input_len}, sequences length={sequences.shape[1]}"
            )

        sequences = sequences.to(device=inputs["input_ids"].device)
        forward_inputs = dict(inputs)
        forward_inputs["input_ids"] = sequences
        forward_inputs["attention_mask"] = cls.build_full_sequence_attention_mask(
            inputs, sequences
        )
        model_kwargs = dict(
            **forward_inputs,
            output_hidden_states=True,
            return_dict=True,
        )
        if use_cache is not None:
            model_kwargs["use_cache"] = use_cache
        with torch.inference_mode():
            outputs = model(**model_kwargs)
        return outputs.hidden_states

    @classmethod
    def extract_generated_all_layer_hidden_states(
        cls,
        model,
        inputs,
        sequences: torch.Tensor,
        input_len: int,
        use_cache: bool | None = None,
    ) -> torch.Tensor:
        """Generated-span hidden states stacked over all decoder layers.

        Returns a tensor shaped ``(num_decoder_layers, T_gen, hidden_size)``. The embedding-layer
        output (``hidden_states[0]``) is intentionally excluded, so for Qwen2.5-VL-7B the leading
        dimension is 28.
        """
        hidden_states = cls._forward_full_sequence_hidden_states(
            model, inputs, sequences, input_len, use_cache=use_cache
        )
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

    @staticmethod
    def _foreground_bbox_from_background_removed_image(
        image: Image.Image,
        background_color: tuple[int, int, int] | None,
    ) -> tuple[int, int, int, int] | None:
        """Infer the foreground bbox from a flat-background image.

        When SAM3 preprocessing is enabled, the segmented image is composited over a constant
        background color. We recover an approximate object box by diffing against that background
        and use its center to bias the final square crop toward the object instead of the global
        image center.
        """
        if background_color is None:
            return None
        background = Image.new("RGB", image.size, background_color)
        return ImageChops.difference(image.convert("RGB"), background).getbbox()

    @staticmethod
    def _resize_and_crop_around_foreground_center(
        image: Image.Image,
        size: int,
        foreground_bbox: tuple[int, int, int, int] | None = None,
    ) -> Image.Image:
        """Resize with aspect ratio preserved, then crop a square around the foreground center.

        The shorter side is scaled to ``size`` so both resized dimensions are at least ``size``.
        The square crop is centered on the foreground bbox center when available; otherwise it
        falls back to the global image center.
        """
        width, height = image.size
        if width <= 0 or height <= 0:
            raise RuntimeError(f"PhysToken image must have positive size, got {(width, height)}")

        scale = size / float(min(width, height))
        resized_width = max(size, int(round(width * scale)))
        resized_height = max(size, int(round(height * scale)))
        resized = image.resize((resized_width, resized_height), Image.LANCZOS).convert(
            "RGB"
        )

        if foreground_bbox is None:
            center_x = width / 2.0
            center_y = height / 2.0
        else:
            x0, y0, x1, y1 = foreground_bbox
            center_x = (x0 + x1) / 2.0
            center_y = (y0 + y1) / 2.0

        scaled_center_x = center_x * resized_width / float(width)
        scaled_center_y = center_y * resized_height / float(height)
        crop_left = int(round(scaled_center_x - size / 2.0))
        crop_top = int(round(scaled_center_y - size / 2.0))
        crop_left = min(max(crop_left, 0), resized_width - size)
        crop_top = min(max(crop_top, 0), resized_height - size)
        crop_box = (crop_left, crop_top, crop_left + size, crop_top + size)
        return resized.crop(crop_box).convert("RGB")

    # ------------------------------------------------------------------ #
    # Online entry point
    # ------------------------------------------------------------------ #
    @staticmethod
    def _normalize_sam3_text_prompts(text_prompts) -> list[list[str]] | None:
        if text_prompts is None:
            return None
        if isinstance(text_prompts, str):
            text_prompts = text_prompts.strip()
            if not text_prompts:
                return None
            if text_prompts[0] in "[{":
                parsed = json.loads(text_prompts)
                if isinstance(parsed, dict):
                    parsed = parsed.get("prompt_groups")
                return PhysTokenEncoder._normalize_sam3_text_prompts(parsed)
            return [[text_prompts]]
        if isinstance(text_prompts, (list, tuple)):
            if not text_prompts:
                return None
            # Default PyTorch collation turns a per-sample JSON string into a one-element list.
            if len(text_prompts) == 1 and isinstance(text_prompts[0], str):
                return PhysTokenEncoder._normalize_sam3_text_prompts(text_prompts[0])
            prompt_groups = []
            for item in text_prompts:
                if isinstance(item, str):
                    group = [item]
                elif isinstance(item, (list, tuple)):
                    group = [
                        str(prompt).strip() for prompt in item if str(prompt).strip()
                    ]
                else:
                    raise RuntimeError(
                        "SAM3 text prompts must be strings or groups of strings, "
                        f"got item type {type(item)}"
                    )
                group = [prompt.strip() for prompt in group if prompt.strip()]
                if group:
                    prompt_groups.append(group)
            return prompt_groups or None
        raise RuntimeError(f"Unsupported SAM3 text prompt type: {type(text_prompts)}")

    @staticmethod
    def _normalize_sam3_confidence_threshold(confidence_threshold) -> float | None:
        if confidence_threshold is None:
            return None
        if isinstance(confidence_threshold, torch.Tensor):
            if confidence_threshold.numel() != 1:
                raise RuntimeError(
                    "SAM3 confidence threshold must be a scalar for batch_size=1, "
                    f"got shape {tuple(confidence_threshold.shape)}"
                )
            return float(confidence_threshold.item())
        if isinstance(confidence_threshold, (list, tuple)):
            if len(confidence_threshold) != 1:
                raise RuntimeError(
                    "SAM3 confidence threshold must be a scalar for batch_size=1, "
                    f"got {len(confidence_threshold)} values"
                )
            return PhysTokenEncoder._normalize_sam3_confidence_threshold(
                confidence_threshold[0]
            )
        return float(confidence_threshold)

    def _prepare_image(
        self,
        image,
        sam3_text_prompts=None,
        sam3_confidence_threshold=None,
    ) -> Image.Image | None:
        """Match the cache script's ``load_first_frame`` post-read processing.

        Accepts a PIL image, an image tensor, or a video/chunk tensor whose first frame should be
        used as the PhysToken evidence. Returns an RGB PIL image with shape ``(image_size,
        image_size)`` after aspect-preserving resize plus a square crop centered on the segmented
        foreground when available. When ``use_legacy_square_resize`` is enabled, falls back to the
        original cache-script behavior: direct ``image_size x image_size`` LANCZOS resize. Returns
        ``None`` when SAM3 preprocessing ran successfully but found no usable foreground mask,
        signaling the caller to skip PhysToken injection.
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
                array = (
                    (array.clamp(0, 1) * 255.0)
                    if array.max() <= 1.0
                    else array.clamp(0, 255)
                )
                array = array.to(torch.uint8)
            else:
                array = array.to(torch.uint8)
            pil_image = Image.fromarray(array.numpy())
        else:
            raise RuntimeError(f"Unsupported PhysToken image type: {type(image)}")

        pil_image = pil_image.convert("RGB")
        foreground_bbox = None
        if getattr(self, "foreground_segmenter", None) is not None:
            segmented = self.foreground_segmenter.remove_background(
                pil_image,
                sam3_text_prompts,
                confidence_threshold=sam3_confidence_threshold,
            )
            if segmented is None:
                # SAM3 ran but found no usable foreground mask: skip PhysToken injection.
                return None
            pil_image = segmented
            if not self.config.use_legacy_square_resize:
                foreground_bbox = self._foreground_bbox_from_background_removed_image(
                    pil_image,
                    getattr(self.foreground_segmenter, "background_color", None),
                )

        size = self.config.image_size
        if self.config.use_legacy_square_resize:
            return pil_image.resize((size, size), Image.LANCZOS).convert("RGB")
        return self._resize_and_crop_around_foreground_center(
            pil_image,
            size=size,
            foreground_bbox=foreground_bbox,
        )

    def compute_phys_decoder_states_online(
        self,
        image,
        sam3_text_prompts=None,
        sam3_confidence_threshold=None,
    ) -> torch.Tensor | None:
        """Compute generated-span all-layer decoder states for one raw first frame.

        Returns ``(num_decoder_layers, T_gen, hidden_size)``, matching the offline cache tensor
        consumed by the PhysToken resampler. ``image`` is the raw first frame of the sampled window
        (PIL image or image tensor); it is resized to the PhysX-Omni input size internally.

        Returns ``None`` when SAM3 preprocessing ran successfully but found no usable foreground
        mask: the sample has no PhysToken evidence, so the caller skips PhysToken injection rather
        than feeding the raw image or zero states through the encoder.
        """
        assert (
            self.model is not None and self.processor is not None
        ), "PhysToken encoder is not initialized"
        from qwen_vl_utils import process_vision_info

        sam3_text_prompts = self._normalize_sam3_text_prompts(sam3_text_prompts)
        sam3_confidence_threshold = self._normalize_sam3_confidence_threshold(
            sam3_confidence_threshold
        )
        prepared_image = self._prepare_image(
            image,
            sam3_text_prompts=sam3_text_prompts,
            sam3_confidence_threshold=sam3_confidence_threshold,
        )
        if prepared_image is None:
            # No usable SAM3 foreground mask: skip PhysToken injection for this sample.
            return None
        messages = self.build_messages(prepared_image, self.prompt)
        text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        image_inputs, video_inputs = process_vision_info(messages)
        inputs = self.processor(
            text=[text],
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt",
        ).to(self.model.device)
        input_len = inputs.input_ids.shape[1]
        generate_kwargs = dict(
            **inputs,
            do_sample=False,
            temperature=0,
            max_length=self.config.max_length,
            return_dict_in_generate=True,
        )
        if self.config.use_cache is not None:
            generate_kwargs["use_cache"] = self.config.use_cache
        with torch.inference_mode():
            outputs = self.model.generate(**generate_kwargs)
        generated_len = outputs.sequences.shape[1] - input_len
        decoder_states_all_layers = self.extract_generated_all_layer_hidden_states(
            self.model,
            inputs,
            outputs.sequences,
            input_len,
            use_cache=self.config.use_cache,
        )
        if decoder_states_all_layers.shape[1] != generated_len:
            raise RuntimeError(
                "PhysToken online shape mismatch: "
                f"decoder_states_all_layers has T_gen={decoder_states_all_layers.shape[1]}, "
                f"generated span has T_gen={generated_len}"
            )
        return decoder_states_all_layers

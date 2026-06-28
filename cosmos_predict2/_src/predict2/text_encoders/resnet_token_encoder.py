# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import attrs
import torch
import torch.nn as nn
import torchvision.transforms.functional as TVF
from PIL import Image, ImageChops
from torchvision.models import ResNet18_Weights, resnet18

from cosmos_predict2._src.imaginaire.flags import SMOKE
from cosmos_predict2._src.imaginaire.utils import log
from cosmos_predict2._src.predict2.text_encoders.phys_token_encoder import (
    PhysTokenEncoder,
    Sam3ForegroundSegmenter,
)


@attrs.define(slots=False)
class ResNetTokenEncoderConfig:
    """Config for the in-process online ResNet token encoder."""

    compute_online: bool = True
    image_size: int = 512
    use_legacy_square_resize: bool = True
    resnet_weights: str | None = "DEFAULT"
    sam3_preprocess: bool = True
    sam3_repo_path: str = "third_party/sam3"
    sam3_checkpoint_path: str | None = "third_party/sam3/checkpoints/sam3.pt"
    sam3_load_from_hf: bool = True
    sam3_device: str | None = None
    sam3_text_prompt: str = "object"
    sam3_confidence_threshold: float = 0.3
    sam3_mask_selection: str = "union"
    sam3_background_color: tuple[int, int, int] = (0, 0, 0)
    sam3_torch_dtype: str = "bfloat16"
    sam3_use_amp: bool = True


class ResNetTokenEncoder(nn.Module):
    """Frozen ResNet-18 encoder for SAM3 foreground RGB images."""

    def __init__(self, config: ResNetTokenEncoderConfig, device: str = "cuda"):
        super().__init__()
        self.config = config
        self.device = device

        if SMOKE:
            self.model = None
            self.foreground_segmenter = None
            return

        weights = self._resolve_weights(config.resnet_weights)
        log.info(f"Instantiating frozen ResNet-18 token encoder with weights={weights} ...")
        self.model = resnet18(weights=weights).to(device)
        self.model.eval()
        self.model.requires_grad_(False)
        self.foreground_segmenter = (
            Sam3ForegroundSegmenter(config, device=config.sam3_device or device) if config.sam3_preprocess else None
        )

        weights_for_norm = weights or ResNet18_Weights.DEFAULT
        preprocess = weights_for_norm.transforms()
        self.register_buffer(
            "image_mean",
            torch.tensor(preprocess.mean, dtype=torch.float32).view(1, 3, 1, 1),
            persistent=False,
        )
        self.register_buffer(
            "image_std",
            torch.tensor(preprocess.std, dtype=torch.float32).view(1, 3, 1, 1),
            persistent=False,
        )
        log.info("Frozen ResNet-18 token encoder instantiated")

    @staticmethod
    def _resolve_weights(weights: str | None):
        if weights is None:
            return None
        if isinstance(weights, str):
            normalized = weights.strip()
            if not normalized or normalized.lower() in {"none", "false"}:
                return None
            if normalized == "DEFAULT":
                return ResNet18_Weights.DEFAULT
            return ResNet18_Weights[normalized]
        raise RuntimeError(f"Unsupported ResNet-18 weights value: {weights!r}")

    @staticmethod
    def _foreground_bbox_from_background_removed_image(
        image: Image.Image,
        background_color: tuple[int, int, int] | None,
    ) -> tuple[int, int, int, int] | None:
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
        width, height = image.size
        if width <= 0 or height <= 0:
            raise RuntimeError(f"ResNet token image must have positive size, got {(width, height)}")

        scale = size / float(min(width, height))
        resized_width = max(size, int(round(width * scale)))
        resized_height = max(size, int(round(height * scale)))
        resized = image.resize((resized_width, resized_height), Image.LANCZOS).convert("RGB")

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
        return resized.crop((crop_left, crop_top, crop_left + size, crop_top + size)).convert("RGB")

    def _prepare_image(
        self,
        image,
        sam3_text_prompts=None,
        sam3_confidence_threshold=None,
    ) -> Image.Image | None:
        if isinstance(image, Image.Image):
            pil_image = image
        elif isinstance(image, torch.Tensor):
            array = image.detach().cpu()
            if array.ndim == 5:
                if array.shape[0] != 1:
                    raise RuntimeError(
                        "ResNet token encoder expects batched video/image tensors to have "
                        f"batch_size=1, got shape {tuple(image.shape)}"
                    )
                array = array[0]
            if array.ndim == 4:
                if array.shape[0] == 1:
                    array = array[0]
                elif array.shape[0] in (1, 3) and array.shape[-1] not in (1, 3):
                    array = array[:, 0]
                elif array.shape[1] in (1, 3):
                    array = array[0]
                elif array.shape[-1] in (1, 3):
                    array = array[0]
                else:
                    raise RuntimeError(
                        "ResNet token encoder expects a batched image tensor or a video tensor "
                        f"whose channel dimension can be identified, got shape {tuple(image.shape)}"
                    )
            if array.ndim != 3:
                raise RuntimeError(
                    "ResNet token encoder expects an image tensor or a video tensor whose first "
                    f"frame can be extracted, got shape {tuple(image.shape)}"
                )
            if array.shape[0] in (1, 3) and array.shape[-1] not in (1, 3):
                array = array.permute(1, 2, 0)
            if torch.is_floating_point(array):
                array = (array.clamp(0, 1) * 255.0) if array.max() <= 1.0 else array.clamp(0, 255)
                array = array.to(torch.uint8)
            else:
                array = array.to(torch.uint8)
            pil_image = Image.fromarray(array.numpy())
        else:
            raise RuntimeError(f"Unsupported ResNet token image type: {type(image)}")

        pil_image = pil_image.convert("RGB")
        foreground_bbox = None
        if self.foreground_segmenter is not None:
            segmented = self.foreground_segmenter.remove_background(
                pil_image,
                sam3_text_prompts,
                confidence_threshold=sam3_confidence_threshold,
            )
            if segmented is None:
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

    def _pil_to_normalized_tensor(self, image: Image.Image) -> torch.Tensor:
        if image.mode != "RGB":
            raise RuntimeError(f"ResNet token image must be RGB, got mode={image.mode}")
        expected_size = (self.config.image_size, self.config.image_size)
        if image.size != expected_size:
            raise RuntimeError(f"ResNet token image must be {expected_size}, got {image.size}")
        tensor = TVF.to_tensor(image).unsqueeze(0).to(device=self.device, dtype=torch.float32)
        return (tensor - self.image_mean) / self.image_std

    def _extract_layer4_tokens(self, image_tensor: torch.Tensor) -> torch.Tensor:
        x = self.model.conv1(image_tensor)
        x = self.model.bn1(x)
        x = self.model.relu(x)
        x = self.model.maxpool(x)
        x = self.model.layer1(x)
        x = self.model.layer2(x)
        x = self.model.layer3(x)
        layer4_block0 = self.model.layer4[0](x)
        layer4_block1 = self.model.layer4[1](layer4_block0)
        features = torch.cat([layer4_block0, layer4_block1], dim=1)
        return features.flatten(2).transpose(1, 2).contiguous()

    def compute_resnet_tokens_online(
        self,
        image,
        sam3_text_prompts=None,
        sam3_confidence_threshold=None,
    ) -> torch.Tensor | None:
        if self.model is None:
            raise RuntimeError("ResNet token encoder model is not initialized in smoke mode.")
        sam3_text_prompts = PhysTokenEncoder._normalize_sam3_text_prompts(sam3_text_prompts)
        sam3_confidence_threshold = PhysTokenEncoder._normalize_sam3_confidence_threshold(sam3_confidence_threshold)
        pil_image = self._prepare_image(
            image,
            sam3_text_prompts=sam3_text_prompts,
            sam3_confidence_threshold=sam3_confidence_threshold,
        )
        if pil_image is None:
            return None
        image_tensor = self._pil_to_normalized_tensor(pil_image)
        with torch.inference_mode():
            return self._extract_layer4_tokens(image_tensor)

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

"""Generic video dataset loader for Cosmos Predict2."""

import json
import os
import random
import traceback
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np
import torch
from decord import VideoReader, cpu
from megatron.core import parallel_state
from torch.utils.data import DataLoader, Dataset, DistributedSampler
from torchvision import transforms as T

from cosmos_predict2._src.imaginaire.lazy_config import LazyCall as L
from cosmos_predict2._src.imaginaire.utils import log
from cosmos_predict2._src.predict2.datasets.local_datasets.dataset_utils import (
    ResizePreprocess,
    ToTensorVideo,
)


class PhysTokenCacheError(RuntimeError):
    pass


class VideoDataset(Dataset):
    def __init__(
        self,
        dataset_dir: str,
        num_frames: int,
        video_size: tuple[int, int],
        prompt_type: str | None = None,  # "long", "short", "medium", or None for auto
        caption_format: str = "auto",  # "text", "json", or "auto"
        video_paths: Optional[list[str]] = None,
        emit_phys_input_image: bool = False,
        sam3_prompt_manifest_path: Optional[str] = None,
        phys_cache_dir: Optional[str] = None,
        text_embeddings_cache_dir: Optional[str] = None,
    ) -> None:
        """Dataset class for loading image-text-to-video generation data.

        Args:
            dataset_dir (str): Base path to the dataset directory
            num_frames (int): Number of frames to load per sequence
            video_size (tuple[int, int]): Target size (H,W) for video frames
            prompt_type (str | None): Which prompt to use from JSON ("long", "short", "medium").
                                     If None, uses the first available prompt type.
                                     Only applicable when using JSON format.
            caption_format (str): Caption format - "text", "json", or "auto" to detect automatically
            emit_phys_input_image (bool): When True, emit ``phys_input_image``: the raw first frame
                of the sampled window (before Cosmos video resizing) as an unbatched [C,H,W] uint8
                tensor. This is the canonical online PhysToken visual input. Defaults to False.
            sam3_prompt_manifest_path (str | None): Optional JSON manifest produced by
                ``scripts/precompute_gr1_sam3_first_frame_masks.py``. The dataset reads only
                ``prompt_groups`` and ``threshold`` from this file; SAM3 still runs online
                in-process from ``phys_input_image`` during training.
            phys_cache_dir (str | None): Optional directory containing one PhysToken cache .pt file per video.
            text_embeddings_cache_dir (str | None): Optional directory containing one text embedding cache .pt file per video.

        Returns dict with:
            - video: RGB frames tensor [T,C,H,W]
            - video_name: Dict with episode/frame metadata
            - phys_input_image: Optional raw first frame of the sampled window [C,H,W] uint8
            - sam3_text_prompts: Optional JSON-serialized prompt groups for online SAM3
            - sam3_confidence_threshold: Optional scalar threshold for online SAM3
            - phys_decoder_states_all_layers: Optional variable-length PhysToken cache tensor
              [num_decoder_layers,T_gen,D_qwen]
            - t5_text_embeddings: Optional cached text embeddings tensor [T_text,D_text]
        """

        super().__init__()
        self.dataset_dir = dataset_dir
        self.sequence_length = num_frames
        self.prompt_type = prompt_type
        self.caption_format = caption_format
        self.emit_phys_input_image = emit_phys_input_image
        self.sam3_prompt_manifest_path = sam3_prompt_manifest_path

        # Determine caption format and directory
        self._setup_caption_format()

        video_dir = os.path.join(self.dataset_dir, "videos")

        if video_paths is None:
            self.video_paths = [
                os.path.join(video_dir, f)
                for f in os.listdir(video_dir)
                if f.endswith(".mp4")
            ]
            self.video_paths = sorted(self.video_paths)
        else:
            self.video_paths = video_paths
        log.info(f"{len(self.video_paths)} videos in total")

        self.sam3_prompt_manifest_entries: dict[str, dict[str, Any]] = {}
        if sam3_prompt_manifest_path is not None:
            manifest_path = self._resolve_dataset_sidecar_path(
                sam3_prompt_manifest_path
            )
            self.sam3_prompt_manifest_path = str(manifest_path)
            self.sam3_prompt_manifest_entries = self._load_sam3_prompt_manifest(
                manifest_path
            )
            kept_video_paths = []
            skipped_video_paths = []
            for video_path in self.video_paths:
                video_basename = Path(video_path).stem
                if video_basename in self.sam3_prompt_manifest_entries:
                    kept_video_paths.append(video_path)
                else:
                    skipped_video_paths.append(video_path)
            self.video_paths = kept_video_paths
            log.info(
                f"SAM3 prompt manifest enabled: kept {len(kept_video_paths)} videos and skipped "
                f"{len(skipped_video_paths)} videos without prompt entries in {manifest_path}"
            )

        self.phys_cache_dir = None
        self.phys_cache_paths: dict[str, Path] = {}
        if phys_cache_dir is not None:
            phys_cache_path = Path(phys_cache_dir)
            if not phys_cache_path.is_absolute():
                phys_cache_path = Path(self.dataset_dir) / phys_cache_path
            self.phys_cache_dir = phys_cache_path
            kept_video_paths = []
            skipped_video_paths = []
            for video_path in self.video_paths:
                video_basename = Path(video_path).stem
                cache_path = self.phys_cache_dir / f"{video_basename}.pt"
                if cache_path.exists():
                    kept_video_paths.append(video_path)
                    self.phys_cache_paths[video_basename] = cache_path
                else:
                    skipped_video_paths.append(video_path)
            self.video_paths = kept_video_paths
            log.info(
                f"PhysToken cache enabled: kept {len(kept_video_paths)} videos and skipped "
                f"{len(skipped_video_paths)} videos without cache under {self.phys_cache_dir}"
            )

        self.text_embeddings_cache_dir = None
        self.text_embeddings_cache_paths: dict[str, Path] = {}
        if text_embeddings_cache_dir is not None:
            text_embeddings_cache_path = Path(text_embeddings_cache_dir)
            if not text_embeddings_cache_path.is_absolute():
                text_embeddings_cache_path = (
                    Path(self.dataset_dir) / text_embeddings_cache_path
                )
            self.text_embeddings_cache_dir = text_embeddings_cache_path
            kept_video_paths = []
            skipped_video_paths = []
            for video_path in self.video_paths:
                video_basename = Path(video_path).stem
                cache_path = self.text_embeddings_cache_dir / f"{video_basename}.pt"
                if cache_path.exists():
                    kept_video_paths.append(video_path)
                    self.text_embeddings_cache_paths[video_basename] = cache_path
                else:
                    skipped_video_paths.append(video_path)
            self.video_paths = kept_video_paths
            log.info(
                f"Text embedding cache enabled: kept {len(kept_video_paths)} videos and skipped "
                f"{len(skipped_video_paths)} videos without cache under {self.text_embeddings_cache_dir}"
            )

        self.num_failed_loads = 0
        self.preprocess = T.Compose(
            [ToTensorVideo(), ResizePreprocess((video_size[0], video_size[1]))]
        )

    def __str__(self) -> str:
        return f"{len(self.video_paths)} samples from {self.dataset_dir}"

    def _resolve_dataset_sidecar_path(self, path: str) -> Path:
        sidecar_path = Path(path)
        if sidecar_path.is_absolute():
            return sidecar_path
        if sidecar_path.exists():
            return sidecar_path
        return Path(self.dataset_dir) / sidecar_path

    @staticmethod
    def _normalize_sam3_prompt_groups(prompt_groups) -> list[list[str]]:
        if not isinstance(prompt_groups, list):
            raise RuntimeError(
                "SAM3 prompt manifest entries must contain prompt_groups as a list."
            )
        normalized_prompt_groups = []
        for group in prompt_groups:
            if isinstance(group, str):
                prompts = [group]
            elif isinstance(group, list):
                prompts = group
            else:
                raise RuntimeError(
                    "SAM3 prompt groups must be strings or lists of strings, "
                    f"got {type(group)}"
                )
            prompts = [str(prompt).strip() for prompt in prompts if str(prompt).strip()]
            if prompts:
                normalized_prompt_groups.append(prompts)
        if not normalized_prompt_groups:
            raise RuntimeError(
                "SAM3 prompt manifest entry has no usable prompt_groups."
            )
        return normalized_prompt_groups

    @classmethod
    def _load_sam3_prompt_manifest(
        cls, manifest_path: Path
    ) -> dict[str, dict[str, Any]]:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        entries = manifest.get("entries", manifest)
        if not isinstance(entries, dict):
            raise RuntimeError(
                f"SAM3 prompt manifest {manifest_path} must contain an entries object."
            )

        normalized_entries = {}
        for key, entry in entries.items():
            if not isinstance(entry, dict):
                raise RuntimeError(
                    f"SAM3 prompt manifest entry {key!r} must be an object."
                )
            if "prompt_groups" not in entry or "threshold" not in entry:
                raise RuntimeError(
                    f"SAM3 prompt manifest entry {key!r} must contain prompt_groups and threshold."
                )
            sample_id = str(entry.get("sample_id", key))
            normalized_entry = {
                "prompt_groups": cls._normalize_sam3_prompt_groups(
                    entry["prompt_groups"]
                ),
                "threshold": float(entry["threshold"]),
            }
            normalized_entries[str(key)] = normalized_entry
            normalized_entries[sample_id] = normalized_entry
        return normalized_entries

    def __len__(self) -> int:
        return len(self.video_paths)

    def _load_video(self, video_path: str) -> tuple[np.ndarray, float]:
        vr = VideoReader(video_path, ctx=cpu(0), num_threads=2)
        total_frames = len(vr)
        if total_frames < self.sequence_length:
            raise ValueError(
                f"Video {video_path} has only {total_frames} frames, "
                f"at least {self.sequence_length} frames are required."
            )

        # randomly sample a sequence of frames
        max_start_idx = total_frames - self.sequence_length
        start_frame = np.random.randint(0, max_start_idx)
        end_frame = start_frame + self.sequence_length
        frame_ids = np.arange(start_frame, end_frame).tolist()

        frame_data = vr.get_batch(frame_ids).asnumpy()
        vr.seek(0)  # set video reader point back to 0 to clean up cache

        try:
            fps = vr.get_avg_fps()
        except Exception:  # failed to read FPS, assume it is 16
            fps = 16
        del vr  # delete the reader to avoid memory leak
        return frame_data, fps

    def _setup_caption_format(self) -> None:
        """Determine the caption format and set up the caption directory."""
        metas_dir = os.path.join(self.dataset_dir, "metas")
        captions_dir = os.path.join(self.dataset_dir, "captions")

        if self.caption_format == "auto":
            # Auto-detect based on directory existence
            if os.path.exists(captions_dir) and any(
                f.endswith(".json") for f in os.listdir(captions_dir)
            ):
                self.caption_format = "json"
                self.caption_dir = captions_dir
            elif os.path.exists(metas_dir) and any(
                f.endswith(".txt") for f in os.listdir(metas_dir)
            ):
                self.caption_format = "text"
                self.caption_dir = metas_dir
            else:
                raise ValueError(
                    f"Could not auto-detect caption format. Neither 'metas/*.txt' nor 'captions/*.json' found in {self.dataset_dir}"
                )
        elif self.caption_format == "json":
            if not os.path.exists(captions_dir):
                raise ValueError(
                    f"JSON format specified but 'captions' directory not found in {self.dataset_dir}"
                )
            self.caption_dir = captions_dir
        elif self.caption_format == "text":
            if not os.path.exists(metas_dir):
                raise ValueError(
                    f"Text format specified but 'metas' directory not found in {self.dataset_dir}"
                )
            self.caption_dir = metas_dir
        else:
            raise ValueError(
                f"Invalid caption_format: {self.caption_format}. Must be 'text', 'json', or 'auto'"
            )

    def _load_text(self, text_source: Path) -> str:
        """Load text caption from file."""
        try:
            return text_source.read_text().strip()
        except Exception as e:
            log.warning(f"Failed to read caption file {text_source}: {e}")
            return ""

    def _load_json_caption(self, json_path: Path) -> str:
        """Load caption from JSON file with prompt type selection."""
        try:
            with open(json_path, "r") as f:
                content = f.read()
                # Handle JSON that might not have top-level object
                if not content.strip().startswith("{"):
                    # Wrap in object if needed
                    data = json.loads("{" + content + "}")
                else:
                    data = json.loads(content)

            # Get the first model's captions (e.g., "qwen3_vl_30b_a3b")
            model_key = next(iter(data.keys()))
            captions = data[model_key]

            if self.prompt_type:
                # Use specified prompt type
                if self.prompt_type in captions:
                    return captions[self.prompt_type]
                else:
                    log.warning(
                        f"Prompt type '{self.prompt_type}' not found in {json_path}. "
                        f"Available: {list(captions.keys())}. Using first available."
                    )

            # Use first available prompt type
            first_prompt = next(iter(captions.values()))
            return first_prompt

        except Exception as e:
            log.warning(f"Failed to read JSON caption file {json_path}: {e}")
            return ""

    def _get_frames(self, video_path: str) -> tuple[torch.Tensor, torch.Tensor, float]:
        frames, fps = self._load_video(video_path)
        frames = frames.astype(np.uint8)
        raw_frames = torch.from_numpy(frames).permute(
            0, 3, 1, 2
        )  # [T, C, H, W], raw resolution
        # Keep the raw first frame of the sampled window (before Cosmos video resizing) so the model
        # can derive window-aligned online PhysToken conditioning from it.
        phys_input_image = raw_frames[0].clone()  # [C, H, W] uint8
        frames = self.preprocess(raw_frames)
        frames = torch.clamp(frames * 255.0, 0, 255).to(torch.uint8)
        return frames, phys_input_image, fps

    def __getitem__(self, index: int) -> dict | Any:
        try:
            data = dict()
            video, phys_input_image, fps = self._get_frames(self.video_paths[index])
            video = video.permute(
                1, 0, 2, 3
            )  # Rearrange from [T, C, H, W] to [C, T, H, W]

            # Load caption based on format
            video_path = self.video_paths[index]
            video_basename = Path(video_path).stem

            if self.caption_format == "json":
                caption_path = os.path.join(self.caption_dir, f"{video_basename}.json")
                caption = self._load_json_caption(Path(caption_path))
            else:  # text format
                caption_path = os.path.join(self.caption_dir, f"{video_basename}.txt")
                caption = self._load_text(Path(caption_path))

            data["video"] = video
            data["ai_caption"] = caption
            if self.emit_phys_input_image:
                # Raw first frame of the sampled window, unbatched [C,H,W] uint8. Default collate at
                # batch_size=1 yields [1,C,H,W], which the in-process online PhysToken encoder reads.
                data["phys_input_image"] = phys_input_image
            if self.sam3_prompt_manifest_entries:
                manifest_entry = self.sam3_prompt_manifest_entries[video_basename]
                # Prompt parsing and threshold search happen offline in the manifest-generation
                # script. Training keeps SAM3 in-process and passes these values to the encoder.
                data["sam3_text_prompts"] = json.dumps(
                    manifest_entry["prompt_groups"], ensure_ascii=True
                )
                data["sam3_confidence_threshold"] = manifest_entry["threshold"]
            if self.phys_cache_dir is not None:
                # PhysToken states are intentionally unpadded; the GR00T LoRA PhysToken path assumes batch_size=1.
                cache = torch.load(
                    self.phys_cache_paths[video_basename], map_location="cpu"
                )
                if "decoder_states_all_layers" not in cache:
                    raise PhysTokenCacheError(
                        f"PhysToken cache file {self.phys_cache_paths[video_basename]} is missing "
                        "decoder_states_all_layers."
                    )
                data["phys_decoder_states_all_layers"] = cache[
                    "decoder_states_all_layers"
                ]
            if self.text_embeddings_cache_dir is not None:
                cache_path = self.text_embeddings_cache_paths[video_basename]
                cache = torch.load(cache_path, map_location="cpu")
                if isinstance(cache, torch.Tensor):
                    text_embeddings = cache
                elif "t5_text_embeddings" in cache:
                    text_embeddings = cache["t5_text_embeddings"]
                elif "text_embeddings" in cache:
                    text_embeddings = cache["text_embeddings"]
                else:
                    raise RuntimeError(
                        f"Text embedding cache file {cache_path} is missing t5_text_embeddings or text_embeddings."
                    )
                if text_embeddings.ndim == 3 and text_embeddings.shape[0] == 1:
                    text_embeddings = text_embeddings.squeeze(0)
                if text_embeddings.ndim != 2:
                    raise RuntimeError(
                        f"Text embedding cache file {cache_path} must contain an unbatched [T_text,D_text] tensor."
                    )
                data["t5_text_embeddings"] = text_embeddings

            _, _, h, w = video.shape

            data["fps"] = fps
            data["image_size"] = torch.tensor([h, w, h, w])
            data["num_frames"] = self.sequence_length
            data["padding_mask"] = torch.zeros(1, h, w)

            return data
        except Exception as e:
            if isinstance(e, PhysTokenCacheError):
                raise
            self.num_failed_loads += 1
            log.warning(
                f"Failed to load video {self.video_paths[index]} (total failures: {self.num_failed_loads}): {e}\n"
                f"{traceback.format_exc()}",
                rank0_only=False,
            )
            # Randomly sample another video
            return self[np.random.randint(len(self.video_paths))]


def get_generic_dataloader(
    dataset: Dataset,
    batch_size: int = 1,
    sampler: Optional[Any] = None,
    num_workers: int = 0,
    pin_memory: bool = False,
    drop_last: bool = False,
    prefetch_factor: Optional[int] = None,
    persistent_workers: bool = False,
    collate_fn: Optional[Callable] = None,
    **kwargs,  # Ignore extra arguments
) -> DataLoader:
    """Create DataLoader with commonly used parameters.

    Args:
        dataset: Dataset instance
        batch_size: Batch size
        sampler: Optional sampler for data loading
        num_workers: Number of worker processes
        pin_memory: Pin memory for CUDA transfer
        drop_last: Drop incomplete last batch
        prefetch_factor: Number of batches to prefetch per worker
        persistent_workers: Keep workers alive between epochs
        collate_fn: Custom collate function
        **kwargs: Extra arguments (ignored)

    Returns:
        Configured DataLoader
    """
    return DataLoader(
        dataset=dataset,
        batch_size=batch_size,
        shuffle=False,  # False when using sampler
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=drop_last,
        prefetch_factor=prefetch_factor,
        persistent_workers=persistent_workers,
        collate_fn=collate_fn,
    )


def get_sampler(dataset) -> DistributedSampler:
    """Create a distributed sampler for the dataset."""
    return DistributedSampler(
        dataset,
        num_replicas=parallel_state.get_data_parallel_world_size(),
        rank=parallel_state.get_data_parallel_rank(),
        shuffle=True,
        seed=0,
    )


def get_train_val_dataloaders(
    dataset_path: str,
    val_percentage: float,
    seed: int,
    video_size: tuple[int, int] = (704, 1280),
):
    video_dir = os.path.join(dataset_path, "videos")
    if not os.path.exists(video_dir):
        log.debug(
            f"Dataset path {dataset_path} does not exist, returning empty dataloaders"
        )
        return dict(), dict()
    video_paths = [
        os.path.join(video_dir, f) for f in os.listdir(video_dir) if f.endswith(".mp4")
    ]
    random.seed(seed)
    random.shuffle(video_paths)

    cutoff = int(len(video_paths) * val_percentage)
    val_video_paths = video_paths[:cutoff]
    train_video_paths = video_paths[cutoff:]

    def get_dataset(video_paths):
        return L(VideoDataset)(
            video_paths=video_paths,
            num_frames=93,
            video_size=video_size,
            dataset_dir=dataset_path,
        )

    ipn_hand_train_dataset = get_dataset(train_video_paths)
    ipn_hand_val_dataset = get_dataset(val_video_paths)

    def get_dataloader(dataset):
        return L(get_generic_dataloader)(
            dataset=dataset,
            sampler=L(get_sampler)(dataset=dataset),
            batch_size=1,
            drop_last=True,
            num_workers=4,
            pin_memory=True,
        )

    return get_dataloader(ipn_hand_train_dataset), get_dataloader(ipn_hand_val_dataset)

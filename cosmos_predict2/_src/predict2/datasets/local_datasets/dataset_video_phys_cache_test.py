from pathlib import Path

import json
import numpy as np
import pytest
import torch
from torch.utils.data._utils.collate import default_collate

from cosmos_predict2._src.predict2.datasets.local_datasets import dataset_video


def _write_minimal_mp4(path: Path) -> None:
    imageio = pytest.importorskip("imageio.v3")
    frames = np.zeros((96, 64, 64, 3), dtype=np.uint8)
    imageio.imwrite(path, frames, fps=16)


def _build_online_dataset(tmp_path: Path) -> dataset_video.VideoDataset:
    dataset_dir = tmp_path / "gr1"
    videos_dir = dataset_dir / "videos"
    metas_dir = dataset_dir / "metas"
    videos_dir.mkdir(parents=True)
    metas_dir.mkdir()

    _write_minimal_mp4(videos_dir / "sample_a.mp4")
    (metas_dir / "sample_a.txt").write_text("pick up the object")

    return dataset_video.VideoDataset(
        dataset_dir=str(dataset_dir),
        num_frames=93,
        video_size=(432, 768),
        emit_phys_input_image=True,
    )


def test_video_dataset_without_phys_input_image_preserves_default_behavior(
    tmp_path: Path,
):
    dataset_dir = tmp_path / "gr1"
    videos_dir = dataset_dir / "videos"
    metas_dir = dataset_dir / "metas"
    videos_dir.mkdir(parents=True)
    metas_dir.mkdir()

    _write_minimal_mp4(videos_dir / "sample_a.mp4")
    (metas_dir / "sample_a.txt").write_text("pick up the object")

    dataset = dataset_video.VideoDataset(
        dataset_dir=str(dataset_dir),
        num_frames=93,
        video_size=(432, 768),
    )

    item = dataset[0]

    assert len(dataset) == 1
    # The canonical online path emits neither cache tensors nor phys_input_image when not requested.
    assert "phys_input_image" not in item
    assert "phys_decoder_states_all_layers" not in item
    assert "t5_text_embeddings" not in item


def test_phys_input_image_is_raw_first_frame_of_sampled_window(
    tmp_path: Path, monkeypatch
):
    dataset = _build_online_dataset(tmp_path)

    # Deterministic frame sequence at raw resolution; frame t is filled with value t so the first
    # frame of the sampled window is unambiguous.
    num_frames = dataset.sequence_length
    raw_h, raw_w = 48, 80
    raw_window = np.stack(
        [
            np.full((raw_h, raw_w, 3), fill_value=t % 256, dtype=np.uint8)
            for t in range(num_frames)
        ]
    )
    monkeypatch.setattr(dataset, "_load_video", lambda video_path: (raw_window, 16.0))

    item = dataset[0]

    assert "phys_input_image" in item
    phys_input_image = item["phys_input_image"]
    # Unbatched [C,H,W] uint8 at the raw (pre-resize) resolution, equal to the window's first frame.
    assert phys_input_image.dtype == torch.uint8
    assert phys_input_image.shape == (3, raw_h, raw_w)
    expected_first_frame = torch.from_numpy(raw_window[0]).permute(2, 0, 1)
    assert torch.equal(phys_input_image, expected_first_frame)

    # The resized training tensor stays at the Cosmos target resolution, independent of phys input.
    assert item["video"].shape[0] == 3
    assert item["video"].shape[2:] == (432, 768)


def test_phys_input_image_no_cache_fields_in_canonical_online_path(tmp_path: Path):
    dataset = _build_online_dataset(tmp_path)

    item = dataset[0]

    assert "phys_input_image" in item
    assert "phys_decoder_states_all_layers" not in item
    assert "phys_decoder_states" not in item
    assert "t5_text_embeddings" not in item


def test_phys_input_image_collates_at_batch_size_one(tmp_path: Path):
    dataset = _build_online_dataset(tmp_path)

    item = dataset[0]
    batch = default_collate([item])

    # batch_size=1 remains the GR1 PhysToken contract; default collate adds a leading batch dim.
    assert batch["phys_input_image"].shape[0] == 1
    assert batch["phys_input_image"].shape[1] == 3
    assert batch["phys_input_image"].dtype == torch.uint8


def test_sam3_prompt_manifest_emits_prompts_and_threshold_without_cutout(
    tmp_path: Path, monkeypatch
):
    dataset_dir = tmp_path / "gr1"
    videos_dir = dataset_dir / "videos"
    metas_dir = dataset_dir / "metas"
    videos_dir.mkdir(parents=True)
    metas_dir.mkdir()

    _write_minimal_mp4(videos_dir / "sample_a.mp4")
    _write_minimal_mp4(videos_dir / "sample_b.mp4")
    (metas_dir / "sample_a.txt").write_text("pick up the object")
    (metas_dir / "sample_b.txt").write_text("pick up another object")
    manifest_path = tmp_path / "manifest.json"
    prompt_groups = [["green bok choy"], ["wire basket", "basket"]]
    manifest_path.write_text(
        json.dumps(
            {
                "version": 1,
                "entries": {
                    "sample_a": {
                        "sample_id": "sample_a",
                        "prompt_groups": prompt_groups,
                        "threshold": 0.2,
                        "cutout_path": "/not/used.png",
                        "mask_path": "/not/used-mask.png",
                    }
                },
            }
        ),
        encoding="utf-8",
    )

    dataset = dataset_video.VideoDataset(
        dataset_dir=str(dataset_dir),
        num_frames=93,
        video_size=(432, 768),
        emit_phys_input_image=True,
        sam3_prompt_manifest_path=str(manifest_path),
    )

    raw_window = np.zeros((dataset.sequence_length, 12, 14, 3), dtype=np.uint8)
    raw_window[0] = 77
    monkeypatch.setattr(dataset, "_load_video", lambda video_path: (raw_window, 16.0))

    item = dataset[0]
    batch = default_collate([item])

    assert len(dataset) == 1
    assert json.loads(item["sam3_text_prompts"]) == prompt_groups
    assert item["sam3_confidence_threshold"] == pytest.approx(0.2)
    assert json.loads(batch["sam3_text_prompts"][0]) == prompt_groups
    assert batch["sam3_confidence_threshold"].item() == pytest.approx(0.2)
    assert torch.equal(
        item["phys_input_image"], torch.from_numpy(raw_window[0]).permute(2, 0, 1)
    )
    assert "phys_decoder_states_all_layers" not in item


def test_video_dataset_without_phys_cache_dir_preserves_default_behavior(
    tmp_path: Path,
):
    dataset_dir = tmp_path / "gr1"
    videos_dir = dataset_dir / "videos"
    metas_dir = dataset_dir / "metas"
    videos_dir.mkdir(parents=True)
    metas_dir.mkdir()

    _write_minimal_mp4(videos_dir / "sample_a.mp4")
    (metas_dir / "sample_a.txt").write_text("pick up the object")

    dataset = dataset_video.VideoDataset(
        dataset_dir=str(dataset_dir),
        num_frames=93,
        video_size=(432, 768),
    )

    item = dataset[0]

    assert len(dataset) == 1
    assert "phys_decoder_states" not in item
    assert "phys_decoder_states_all_layers" not in item

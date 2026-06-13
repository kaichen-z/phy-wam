from pathlib import Path

import numpy as np
import pytest
import torch

from cosmos_predict2._src.predict2.datasets.local_datasets import dataset_video


def _write_minimal_mp4(path: Path) -> None:
    imageio = pytest.importorskip("imageio.v3")
    frames = np.zeros((96, 64, 64, 3), dtype=np.uint8)
    imageio.imwrite(path, frames, fps=16)


def test_video_dataset_without_phys_cache_dir_preserves_default_behavior(tmp_path: Path):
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


def test_video_dataset_rejects_legacy_phys_decoder_states_cache(tmp_path: Path):
    dataset_dir = tmp_path / "gr1"
    videos_dir = dataset_dir / "videos"
    metas_dir = dataset_dir / "metas"
    cache_dir = dataset_dir / "phys_cache"
    videos_dir.mkdir(parents=True)
    metas_dir.mkdir()
    cache_dir.mkdir()

    _write_minimal_mp4(videos_dir / "sample_a.mp4")
    (metas_dir / "sample_a.txt").write_text("pick up the object")

    decoder_states = torch.randn(7, 2048, dtype=torch.bfloat16)
    torch.save(
        {
            "decoder_states": decoder_states,
            "generated_token_ids": torch.arange(7),
            "generated_text": "Name: object",
            "frame_index": 0,
            "source_video": "videos/sample_a.mp4",
        },
        cache_dir / "sample_a.pt",
    )

    dataset = dataset_video.VideoDataset(
        dataset_dir=str(dataset_dir),
        num_frames=93,
        video_size=(432, 768),
        phys_cache_dir="phys_cache",
    )

    with pytest.raises(RuntimeError, match="missing decoder_states_all_layers"):
        dataset[0]


def test_video_dataset_loads_all_layer_phys_decoder_states(tmp_path: Path):
    dataset_dir = tmp_path / "gr1"
    videos_dir = dataset_dir / "videos"
    metas_dir = dataset_dir / "metas"
    cache_dir = dataset_dir / "phys_cache"
    videos_dir.mkdir(parents=True)
    metas_dir.mkdir()
    cache_dir.mkdir()

    _write_minimal_mp4(videos_dir / "sample_a.mp4")
    (metas_dir / "sample_a.txt").write_text("pick up the object")

    decoder_states_all_layers = torch.randn(28, 7, 3584, dtype=torch.bfloat16)
    torch.save(
        {
            "decoder_states_all_layers": decoder_states_all_layers,
            "generated_token_ids": torch.arange(7),
            "generated_text": "Name: object",
            "frame_index": 0,
            "source_video": "videos/sample_a.mp4",
        },
        cache_dir / "sample_a.pt",
    )

    dataset = dataset_video.VideoDataset(
        dataset_dir=str(dataset_dir),
        num_frames=93,
        video_size=(432, 768),
        phys_cache_dir="phys_cache",
    )

    item = dataset[0]

    assert "phys_decoder_states_all_layers" in item
    assert "phys_decoder_states" not in item
    assert torch.equal(item["phys_decoder_states_all_layers"], decoder_states_all_layers)


def test_video_dataset_uses_path_stem_for_phys_cache_with_mp4_in_name(tmp_path: Path):
    dataset_dir = tmp_path / "gr1"
    videos_dir = dataset_dir / "videos"
    metas_dir = dataset_dir / "metas"
    cache_dir = dataset_dir / "phys_cache"
    videos_dir.mkdir(parents=True)
    metas_dir.mkdir()
    cache_dir.mkdir()

    _write_minimal_mp4(videos_dir / "foo.mp4.clip.mp4")
    (metas_dir / "foo.mp4.clip.txt").write_text("pick up the object")

    decoder_states_all_layers = torch.randn(28, 7, 3584, dtype=torch.bfloat16)
    torch.save(
        {
            "decoder_states_all_layers": decoder_states_all_layers,
            "generated_token_ids": torch.arange(7),
            "generated_text": "Name: object",
            "frame_index": 0,
            "source_video": "videos/foo.mp4.clip.mp4",
        },
        cache_dir / "foo.mp4.clip.pt",
    )

    dataset = dataset_video.VideoDataset(
        dataset_dir=str(dataset_dir),
        num_frames=93,
        video_size=(432, 768),
        phys_cache_dir="phys_cache",
    )

    item = dataset[0]

    assert len(dataset) == 1
    assert Path(dataset.video_paths[0]).name == "foo.mp4.clip.mp4"
    assert "phys_decoder_states" not in item
    assert torch.equal(item["phys_decoder_states_all_layers"], decoder_states_all_layers)


def test_video_dataset_filters_missing_phys_cache(tmp_path: Path):
    dataset_dir = tmp_path / "gr1"
    videos_dir = dataset_dir / "videos"
    metas_dir = dataset_dir / "metas"
    cache_dir = dataset_dir / "phys_cache"
    videos_dir.mkdir(parents=True)
    metas_dir.mkdir()
    cache_dir.mkdir()

    _write_minimal_mp4(videos_dir / "has_cache.mp4")
    _write_minimal_mp4(videos_dir / "missing_cache.mp4")
    (metas_dir / "has_cache.txt").write_text("caption")
    (metas_dir / "missing_cache.txt").write_text("caption")
    torch.save(
        {
            "decoder_states_all_layers": torch.randn(28, 5, 3584),
            "generated_token_ids": torch.arange(5),
            "generated_text": "Name: object",
            "frame_index": 0,
            "source_video": "videos/has_cache.mp4",
        },
        cache_dir / "has_cache.pt",
    )

    dataset = dataset_video.VideoDataset(
        dataset_dir=str(dataset_dir),
        num_frames=93,
        video_size=(432, 768),
        phys_cache_dir="phys_cache",
    )

    assert len(dataset) == 1
    assert Path(dataset.video_paths[0]).name == "has_cache.mp4"


def test_video_dataset_loads_text_embeddings_cache(tmp_path: Path):
    dataset_dir = tmp_path / "gr1"
    videos_dir = dataset_dir / "videos"
    metas_dir = dataset_dir / "metas"
    cache_dir = dataset_dir / "reason1_embeddings"
    videos_dir.mkdir(parents=True)
    metas_dir.mkdir()
    cache_dir.mkdir()

    _write_minimal_mp4(videos_dir / "sample_a.mp4")
    (metas_dir / "sample_a.txt").write_text("pick up the object")
    embeddings = torch.randn(4, 6, dtype=torch.bfloat16)
    torch.save({"t5_text_embeddings": embeddings}, cache_dir / "sample_a.pt")

    dataset = dataset_video.VideoDataset(
        dataset_dir=str(dataset_dir),
        num_frames=93,
        video_size=(432, 768),
        text_embeddings_cache_dir="reason1_embeddings",
    )

    item = dataset[0]

    assert torch.equal(item["t5_text_embeddings"], embeddings)


def test_video_dataset_filters_missing_text_embeddings_cache(tmp_path: Path):
    dataset_dir = tmp_path / "gr1"
    videos_dir = dataset_dir / "videos"
    metas_dir = dataset_dir / "metas"
    cache_dir = dataset_dir / "reason1_embeddings"
    videos_dir.mkdir(parents=True)
    metas_dir.mkdir()
    cache_dir.mkdir()

    _write_minimal_mp4(videos_dir / "has_cache.mp4")
    _write_minimal_mp4(videos_dir / "missing_cache.mp4")
    (metas_dir / "has_cache.txt").write_text("caption")
    (metas_dir / "missing_cache.txt").write_text("caption")
    torch.save({"t5_text_embeddings": torch.randn(4, 6)}, cache_dir / "has_cache.pt")

    dataset = dataset_video.VideoDataset(
        dataset_dir=str(dataset_dir),
        num_frames=93,
        video_size=(432, 768),
        text_embeddings_cache_dir="reason1_embeddings",
    )

    assert len(dataset) == 1
    assert Path(dataset.video_paths[0]).name == "has_cache.mp4"

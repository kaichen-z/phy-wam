from pathlib import Path
from types import SimpleNamespace

from scripts.cache_reason1_embeddings_for_gr1_dataset import (
    collect_video_caption_pairs,
    find_local_hf_snapshot,
    resolve_output_dir,
    set_tokenizer_cache_dir,
)


def test_collect_video_caption_pairs_matches_videos_to_text_prompts(tmp_path: Path):
    dataset_dir = tmp_path / "gr1"
    videos_dir = dataset_dir / "videos"
    metas_dir = dataset_dir / "metas"
    videos_dir.mkdir(parents=True)
    metas_dir.mkdir()
    (videos_dir / "sample_a.mp4").touch()
    (metas_dir / "sample_a.txt").write_text("pick up the object")

    pairs = collect_video_caption_pairs(dataset_dir)

    assert len(pairs) == 1
    assert pairs[0].video_path == videos_dir / "sample_a.mp4"
    assert pairs[0].caption == "pick up the object"


def test_resolve_output_dir_defaults_under_dataset(tmp_path: Path):
    dataset_dir = tmp_path / "gr1"

    assert resolve_output_dir(dataset_dir, "reason1_embeddings") == dataset_dir / "reason1_embeddings"


def test_set_tokenizer_cache_dir_updates_lazy_tokenizer_config():
    config = SimpleNamespace(model_config=SimpleNamespace(tokenizer=SimpleNamespace(cache_dir=None)))

    set_tokenizer_cache_dir(config, "/tmp/qwen-tokenizer")

    assert config.model_config.tokenizer.cache_dir == "/tmp/qwen-tokenizer"


def test_find_local_hf_snapshot_uses_hf_home(monkeypatch, tmp_path: Path):
    hf_home = tmp_path / "huggingface"
    snapshot = hf_home / "hub" / "models--nvidia--Cosmos-Reason1-7B" / "snapshots" / "abc123"
    snapshot.mkdir(parents=True)
    monkeypatch.setenv("HF_HOME", str(hf_home))

    assert find_local_hf_snapshot("nvidia/Cosmos-Reason1-7B") == str(snapshot)

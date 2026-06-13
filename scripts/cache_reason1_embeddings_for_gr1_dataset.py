import argparse
import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class VideoCaptionPair:
    video_path: Path
    caption_path: Path
    caption: str


def collect_video_caption_pairs(dataset_dir: str | Path) -> list[VideoCaptionPair]:
    dataset_dir = Path(dataset_dir)
    video_dir = dataset_dir / "videos"
    metas_dir = dataset_dir / "metas"
    if not video_dir.is_dir():
        raise FileNotFoundError(f"GR1 video directory not found: {video_dir}")
    if not metas_dir.is_dir():
        raise FileNotFoundError(f"GR1 metas directory not found: {metas_dir}")

    pairs = []
    for video_path in sorted(video_dir.glob("*.mp4")):
        caption_path = metas_dir / f"{video_path.stem}.txt"
        if not caption_path.exists():
            raise FileNotFoundError(f"Missing caption for {video_path}: expected {caption_path}")
        pairs.append(
            VideoCaptionPair(
                video_path=video_path,
                caption_path=caption_path,
                caption=caption_path.read_text(encoding="utf-8").strip(),
            )
        )
    return pairs


def resolve_output_dir(dataset_dir: str | Path, output_dir: str | Path) -> Path:
    output_path = Path(output_dir)
    if output_path.is_absolute():
        return output_path
    return Path(dataset_dir) / output_path


def find_local_hf_snapshot(repo_id: str) -> str | None:
    repo_dir = "models--" + repo_id.replace("/", "--")
    hf_homes = [Path(os.environ.get("HF_HOME", ".cache/huggingface")), Path(".cache/huggingface")]
    for hf_home in hf_homes:
        snapshots_dir = hf_home / "hub" / repo_dir / "snapshots"
        if not snapshots_dir.is_dir():
            continue
        snapshots = sorted(path for path in snapshots_dir.iterdir() if path.is_dir())
        if snapshots:
            return str(snapshots[-1])
    return None


def set_tokenizer_cache_dir(config, tokenizer_cache_dir: str | None) -> None:
    if tokenizer_cache_dir is not None:
        config.model_config.tokenizer.cache_dir = tokenizer_cache_dir


def cache_reason1_embeddings(
    dataset_dir: str | Path,
    output_dir: str | Path,
    batch_size: int,
    overwrite: bool,
    limit: int | None,
    ckpt_path: str | None,
    s3_credential_path: str | None,
    tokenizer_cache_dir: str | None,
    device: str,
) -> None:
    import torch

    from cosmos_predict2._src.imaginaire.utils.embedding_concat_strategy import EmbeddingConcatStrategy
    from cosmos_predict2._src.predict2.text_encoders.text_encoder import TextEncoder, TextEncoderConfig

    if batch_size <= 0:
        raise ValueError(f"batch_size must be positive, got {batch_size}")

    dataset_path = Path(dataset_dir)
    cache_dir = resolve_output_dir(dataset_path, output_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    pairs = collect_video_caption_pairs(dataset_path)
    if limit is not None:
        pairs = pairs[:limit]
    if not pairs:
        raise RuntimeError(f"No mp4 videos found under {dataset_path / 'videos'}")

    config_kwargs = {
        "compute_online": True,
        "embedding_concat_strategy": str(EmbeddingConcatStrategy.FULL_CONCAT),
    }
    if ckpt_path is None:
        ckpt_path = find_local_hf_snapshot("nvidia/Cosmos-Reason1-7B")
    if ckpt_path is not None:
        config_kwargs["ckpt_path"] = ckpt_path
    if s3_credential_path is not None:
        config_kwargs["s3_credential_path"] = s3_credential_path
    if tokenizer_cache_dir is None:
        tokenizer_cache_dir = find_local_hf_snapshot("Qwen/Qwen2.5-VL-7B-Instruct")
    text_encoder_config = TextEncoderConfig(**config_kwargs)
    set_tokenizer_cache_dir(text_encoder_config, tokenizer_cache_dir)
    encoder = TextEncoder(text_encoder_config, device=device)

    pending_pairs = []
    skipped_existing = 0
    for pair in pairs:
        cache_path = cache_dir / f"{pair.video_path.stem}.pt"
        if cache_path.exists() and not overwrite:
            skipped_existing += 1
            continue
        pending_pairs.append(pair)

    cached = 0
    for start in range(0, len(pending_pairs), batch_size):
        batch = pending_pairs[start : start + batch_size]
        embeddings = encoder.compute_text_embeddings_online(
            {"ai_caption": [pair.caption for pair in batch]},
            "ai_caption",
        )
        for pair, embedding in zip(batch, embeddings):
            cache_path = cache_dir / f"{pair.video_path.stem}.pt"
            torch.save(
                {
                    "t5_text_embeddings": embedding.detach().cpu().to(torch.bfloat16).contiguous(),
                    "caption": pair.caption,
                    "source_video": pair.video_path.relative_to(dataset_path).as_posix(),
                    "embedding_concat_strategy": str(EmbeddingConcatStrategy.FULL_CONCAT),
                },
                cache_path,
            )
            cached += 1
            print(f"cached {cache_path}")

    print(f"Reason1 embedding cache complete: cached={cached}, skipped_existing={skipped_existing}, dir={cache_dir}")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-dir", "--dataset_path", default="datasets/benchmark_train/gr1")
    parser.add_argument("--output-dir", "--output_dir", default="reason1_embeddings")
    parser.add_argument("--batch-size", "--batch_size", type=int, default=1)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--ckpt-path", "--ckpt_path", default=None)
    parser.add_argument("--s3-credential-path", "--s3_credential_path", default=None)
    parser.add_argument("--tokenizer-cache-dir", "--tokenizer_cache_dir", default=None)
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cache_reason1_embeddings(
        dataset_dir=args.dataset_dir,
        output_dir=args.output_dir,
        batch_size=args.batch_size,
        overwrite=args.overwrite,
        limit=args.limit,
        ckpt_path=args.ckpt_path,
        s3_credential_path=args.s3_credential_path,
        tokenizer_cache_dir=args.tokenizer_cache_dir,
        device=args.device,
    )


if __name__ == "__main__":
    main()

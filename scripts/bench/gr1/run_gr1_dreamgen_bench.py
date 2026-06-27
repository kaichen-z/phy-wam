#!/usr/bin/env python3
"""Run GR1 DreamGen Bench generation and optional scoring for one checkpoint."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

from cosmos_oss.init import cleanup_environment, init_environment

from generation import load_samples, run_generation
from scoring import run_scores


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", type=Path, default=Path("datasets/benchmark_train/gr1"))
    parser.add_argument("--num-samples", type=int, default=5)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--checkpoint-path", type=Path, required=True)
    parser.add_argument("--checkpoint-is-merged", action="store_true")
    parser.add_argument("--run-name")
    parser.add_argument("--experiment", default="predict2_phystoken_only_training_2b_groot_gr1_480")
    parser.add_argument("--merge-ema", action="store_true")
    parser.add_argument("--overwrite-merged-checkpoint", action="store_true")
    parser.add_argument("--skip-generation", action="store_true")
    parser.add_argument("--score-modes", default="none", help="none, qwen, videocon, or qwen,videocon")
    parser.add_argument(
        "--qwen-model",
        type=Path,
        default=Path(".cache/huggingface/hub/models--Qwen--Qwen2.5-VL-7B-Instruct/snapshots"),
    )
    parser.add_argument("--videocon-python")
    parser.add_argument("--videophy-repo", type=Path, default=Path("/tmp/videophy"))
    parser.add_argument("--videocon-checkpoint", type=Path, default=Path(".cache/videocon_physics_hf"))
    return parser.parse_args()


def configure_hf_env() -> None:
    hf_home = Path(".cache/huggingface").resolve()
    if "HF_HOME" not in os.environ and hf_home.exists():
        os.environ["HF_HOME"] = str(hf_home)
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")


def output_root(path: Path | None) -> Path:
    if path:
        return path.resolve()
    return (Path("outputs") / f"gr1_dreamgen_eval_{datetime.now():%Y%m%d_%H%M%S}").resolve()


def infer_run_name(checkpoint_path: Path) -> str:
    checkpoint_path = Path(str(checkpoint_path).rstrip("/"))
    name = checkpoint_path.stem if checkpoint_path.suffix else checkpoint_path.name
    return checkpoint_path.parent.name if name in {"model", "merged", "checkpoint"} else name


def resolve_checkpoint(args: argparse.Namespace, root: Path, run_name: str) -> Path:
    checkpoint_path = args.checkpoint_path.expanduser()
    if args.checkpoint_is_merged:
        return checkpoint_path.resolve()

    merged_path = root / "merged_checkpoints" / run_name / "model.pt"
    if merged_path.exists() and not args.overwrite_merged_checkpoint:
        return merged_path

    cmd = [
        sys.executable,
        str(Path(__file__).with_name("merge_gr1_checkpoint.py").resolve()),
        "--checkpoint-path",
        str(checkpoint_path),
        "--output-path",
        str(merged_path),
    ]
    if args.merge_ema:
        cmd.append("--ema")
    if args.overwrite_merged_checkpoint:
        cmd.append("--overwrite")
    subprocess.run(cmd, check=True)
    return merged_path


def main() -> None:
    args = parse_args()
    configure_hf_env()

    root = output_root(args.output_root)
    root.mkdir(parents=True, exist_ok=True)
    runs_dir = root / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)

    run_name = args.run_name or infer_run_name(args.checkpoint_path)
    checkpoint_path = resolve_checkpoint(args, root, run_name)
    samples = load_samples(args.dataset_root.resolve(), args.num_samples)

    if not args.skip_generation:
        run_generation(
            run_dir=runs_dir / run_name,
            checkpoint_path=checkpoint_path,
            experiment=args.experiment or None,
            samples=samples,
        )

    score_csv = run_scores(args, root, runs_dir, run_name, samples)

if __name__ == "__main__":
    init_environment()
    try:
        main()
    finally:
        cleanup_environment()

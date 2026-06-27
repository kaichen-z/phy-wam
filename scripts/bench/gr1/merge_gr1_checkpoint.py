#!/usr/bin/env python3
"""Merge one GR1 distributed checkpoint into one torch checkpoint."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import torch
from torch.distributed.checkpoint.format_utils import dcp_to_torch_save


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint-path", type=Path, required=True)
    parser.add_argument("--output-path", type=Path, required=True)
    parser.add_argument("--ema", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def model_dir(path: Path) -> Path:
    path = path.expanduser().resolve()
    return path / "model" if (path / "model").is_dir() else path


def select_weights(state: dict, use_ema: bool) -> dict:
    weights = {}
    for key, value in state.items():
        if use_ema and key.startswith("net_ema."):
            weights[key.replace("net_ema.", "net.", 1)] = value
        elif not use_ema and key.startswith("net."):
            weights[key] = value
        elif not key.startswith(("net.", "net_ema.")):
            weights[key] = value
    return weights


def dominant_dtype(state: dict) -> torch.dtype:
    counts = Counter()
    for value in state.values():
        if isinstance(value, torch.Tensor) and value.is_floating_point():
            counts[value.dtype] += value.numel()
    return counts.most_common(1)[0][0]


def cast_floats(state: dict, dtype: torch.dtype) -> dict:
    return {
        key: value.to(dtype=dtype) if isinstance(value, torch.Tensor) and value.is_floating_point() else value
        for key, value in state.items()
    }


def main() -> None:
    args = parse_args()
    output_path = args.output_path.expanduser().resolve()
    if output_path.exists() and not args.overwrite:
        print(f"Merged checkpoint already exists: {output_path}")
        return

    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_name(output_path.stem + ".full.tmp.pt")
    tmp_path.unlink(missing_ok=True)
    try:
        dcp_to_torch_save(model_dir(args.checkpoint_path), tmp_path)
        weights = select_weights(torch.load(tmp_path, map_location="cpu", weights_only=False), args.ema)
        torch.save(cast_floats(weights, dominant_dtype(weights)), output_path)
    finally:
        tmp_path.unlink(missing_ok=True)
    print(f"Wrote merged checkpoint: {output_path}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Run a small DreamGen Bench-style evaluation on GR1."""

from __future__ import annotations

import argparse
import csv
import gc
import json
import os
import shutil
import subprocess
import sys
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

import torch
from cosmos_oss.init import cleanup_environment, init_environment, init_output_dir

from cosmos_predict2._src.imaginaire.lazy_config.lazy import LazyConfig
from cosmos_predict2._src.imaginaire.visualize.video import save_img_or_video
from cosmos_predict2._src.predict2.inference.video2world import Video2WorldInference
from cosmos_predict2.config import InferenceArguments, SetupArguments


RESOLUTION = "432,768"
NUM_OUTPUT_FRAMES = 93
GUIDANCE = 7
SEED = 0


@dataclass(frozen=True)
class Sample:
    sample_id: str
    numeric_id: int
    video_path: Path
    meta_path: Path
    prompt: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", type=Path, default=Path("datasets/benchmark_train/gr1"))
    parser.add_argument("--num-samples", type=int, default=5)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument(
        "--base-checkpoint",
        type=Path,
        default=Path(
            ".cache/huggingface/hub/models--nvidia--Cosmos-Predict2.5-2B/snapshots/"
            "15a82a2ec231bc318692aa0456a36537c806e7d4/base/post-trained/"
            "81edfebe-bd6a-4039-8c1d-737df1a790bf_ema_bf16.pt"
        ),
    )
    parser.add_argument(
        "--phys-dcp-checkpoint",
        type=Path,
        default=Path(
            "outputs/imaginaire_phys_token_gpu1/cosmos_predict_v2p5/lora/"
            "2b_groot_gr1_480_phys_token/checkpoints/iter_000004600"
        ),
    )
    parser.add_argument(
        "--phys-experiment",
        default="predict2_lora_training_2b_groot_gr1_480_phys_token",
    )
    parser.add_argument(
        "--qwen-model",
        type=Path,
        default=Path(
            ".cache/huggingface/hub/models--Qwen--Qwen2.5-VL-7B-Instruct/snapshots"
        ),
    )
    parser.add_argument("--videophy-repo", type=Path, default=Path("/tmp/videophy"))
    parser.add_argument("--videocon-checkpoint", type=Path, default=Path(".cache/videocon_physics_hf"))
    parser.add_argument("--videophy-venv", type=Path, default=Path(".cache/videophy-venv"))
    parser.add_argument("--skip-generation", action="store_true")
    parser.add_argument("--skip-qwen", action="store_true")
    parser.add_argument("--skip-pa2", action="store_true")
    return parser.parse_args()


def timestamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def configure_hf_env() -> None:
    workspace_hf_home = Path(".cache/huggingface").resolve()
    if "HF_HOME" not in os.environ and workspace_hf_home.exists():
        os.environ["HF_HOME"] = str(workspace_hf_home)
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")


def clean_prompt(text: str) -> str:
    prefix = "The robot arm is performing a task. "
    text = text.strip()
    if text.startswith(prefix):
        return text[len(prefix) :].strip()
    return text


def load_samples(dataset_root: Path, limit: int) -> list[Sample]:
    videos_dir = dataset_root / "videos"
    metas_dir = dataset_root / "metas"
    videos = sorted(videos_dir.glob("*.mp4"), key=lambda path: int(path.stem))
    if not videos:
        raise FileNotFoundError(f"No videos found under {videos_dir}")

    samples: list[Sample] = []
    for video_path in videos[:limit]:
        numeric_id = int(video_path.stem)
        meta_path = metas_dir / f"{video_path.stem}.txt"
        if not meta_path.exists():
            raise FileNotFoundError(f"Missing prompt file for {video_path.name}: {meta_path}")
        samples.append(
            Sample(
                sample_id=f"gr1_{numeric_id:04d}",
                numeric_id=numeric_id,
                video_path=video_path.resolve(),
                meta_path=meta_path.resolve(),
                prompt=clean_prompt(meta_path.read_text()),
            )
        )
    return samples


def resolve_output_root(output_root: Path | None) -> Path:
    if output_root is not None:
        return output_root.resolve()
    return (Path("outputs") / f"gr1_dreamgen_eval_{timestamp()}").resolve()


def resolve_qwen_model(model_root: Path) -> Path:
    model_root = model_root.resolve()
    if model_root.name != "snapshots":
        return model_root
    snapshots = sorted(path for path in model_root.iterdir() if path.is_dir())
    if not snapshots:
        raise FileNotFoundError(f"No Qwen snapshots found under {model_root}")
    return snapshots[0]


def convert_dcp_to_pt(iter_dir: Path, destination: Path) -> Path:
    destination.mkdir(parents=True, exist_ok=True)
    ckpt_path = destination / "model_ema_bf16.pt"
    if ckpt_path.exists():
        return ckpt_path

    model_dir = iter_dir / "model"
    if not model_dir.exists():
        raise FileNotFoundError(f"Missing DCP model directory: {model_dir}")

    cmd = [sys.executable, "scripts/convert_distcp_to_pt.py", str(model_dir), str(destination)]
    subprocess.run(cmd, check=True)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Conversion did not produce {ckpt_path}")
    return ckpt_path


def materialize_pt_checkpoint(src: Path, destination: Path) -> Path:
    destination.mkdir(parents=True, exist_ok=True)
    target = destination / src.name
    if target.exists():
        return target
    shutil.copyfile(src, target, follow_symlinks=True)
    return target


def build_inference_samples(samples: list[Sample]) -> list[InferenceArguments]:
    return [
        InferenceArguments.model_validate(
            {
                "name": sample.sample_id,
                "prompt": sample.prompt,
                "inference_type": "video2world",
                "input_path": sample.video_path,
                "resolution": RESOLUTION,
                "num_output_frames": NUM_OUTPUT_FRAMES,
                "guidance": GUIDANCE,
                "seed": SEED,
            }
        )
        for sample in samples
    ]


def run_generation(
    run_dir: Path,
    checkpoint_path: Path,
    experiment: str | None,
    samples: list[Sample],
) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    init_output_dir(run_dir, profile=False)

    setup = SetupArguments.model_validate(
        {
            "output_dir": run_dir,
            "model": "2B/post-trained",
            "checkpoint_path": str(checkpoint_path.resolve()),
            "experiment": experiment,
            "disable_guardrails": True,
            "keep_going": False,
        }
    )

    pipe = Video2WorldInference(
        experiment_name=setup.experiment,
        ckpt_path=setup.checkpoint_path,
        s3_credential_path="",
        context_parallel_size=setup.context_parallel_size,
        config_file=setup.config_file,
        experiment_opts=[],
        offload_diffusion_model=setup.offload_diffusion_model,
        offload_text_encoder=setup.offload_text_encoder,
        offload_tokenizer=setup.offload_tokenizer,
    )
    LazyConfig.save_yaml(pipe.config, run_dir / "config.yaml")
    try:
        for sample_args in build_inference_samples(samples):
            output_path = run_dir / sample_args.name
            output_path.with_suffix(".json").write_text(sample_args.model_dump_json())
            video = pipe.generate_vid2world(
                prompt=sample_args.prompt,
                input_path=str(sample_args.input_path),
                guidance=sample_args.guidance,
                num_video_frames=sample_args.num_output_frames,
                num_latent_conditional_frames=sample_args.num_input_frames,
                resolution=sample_args.resolution,
                seed=sample_args.seed,
                negative_prompt=sample_args.negative_prompt,
                num_steps=sample_args.num_steps,
                t5_text_embeddings_path=None,
            )
            video = (1.0 + video[0]) / 2
            save_img_or_video(video, str(output_path), fps=16)
    finally:
        del pipe
        gc.collect()
        torch.cuda.empty_cache()


def write_manifest(output_root: Path, samples: list[Sample], runs: list[dict[str, str]]) -> Path:
    manifest_path = output_root / "manifest.json"
    manifest = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "samples": [asdict(sample) | {"video_path": str(sample.video_path), "meta_path": str(sample.meta_path)} for sample in samples],
        "runs": runs,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    return manifest_path


def run_qwen_eval(
    output_root: Path,
    runs_dir: Path,
    run_names: list[str],
    sample_ids: list[str],
    qwen_model: Path,
) -> tuple[Path, Path]:
    jsonl_path = output_root / "qwen_if_pa_i.jsonl"
    summary_path = output_root / "qwen_if_pa_i_summary.json"
    cmd = [
        sys.executable,
        "scripts/eval_gr1_if_pa_qwen.py",
        "--model",
        str(qwen_model),
        "--output-root",
        str(runs_dir),
        "--ids",
        *sample_ids,
        "--runs",
        *run_names,
        "--out-jsonl",
        str(jsonl_path),
        "--out-summary",
        str(summary_path),
    ]
    subprocess.run(cmd, check=True)
    return jsonl_path, summary_path


def ensure_videophy_env(videophy_repo: Path, venv_dir: Path) -> Path:
    python_bin = venv_dir / "bin" / "python"
    stamp = venv_dir / ".videophy_ready"
    if stamp.exists() and python_bin.exists():
        return python_bin

    if venv_dir.exists():
        shutil.rmtree(venv_dir)
    subprocess.run([sys.executable, "-m", "venv", "--system-site-packages", str(venv_dir)], check=True)
    pip_bin = venv_dir / "bin" / "pip"
    subprocess.run([str(pip_bin), "install", "--upgrade", "pip", "wheel", "setuptools"], check=True)
    subprocess.run(
        [
            str(pip_bin),
            "install",
            "transformers==4.49.0",
            "tokenizers==0.21.1",
            "opencv-python-headless==4.13.0.92",
            "icecream",
            "flask",
            "ruamel.yaml",
            "markdown2",
            "sconf",
            "tensorboardX",
            "h5py",
            "chardet",
        ],
        check=True,
    )
    stamp.write_text("ok\n")
    return python_bin


def ensure_videocon_checkpoint(checkpoint_dir: Path) -> Path:
    weights_path = checkpoint_dir / "pytorch_model.bin"
    if weights_path.exists() and weights_path.stat().st_size > 1_000_000_000:
        return checkpoint_dir

    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    if "HF_HOME" in os.environ:
        env["HF_HOME"] = os.environ["HF_HOME"]
    subprocess.run(
        [
            "uvx",
            "hf>=1.3.5",
            "download",
            "videophysics/videocon_physics",
            "--repo-type",
            "model",
            "--local-dir",
            str(checkpoint_dir),
            "--include",
            "*",
        ],
        check=True,
        env=env,
    )
    if not weights_path.exists():
        raise FileNotFoundError(f"VideoCon-Physics download did not produce {weights_path}")
    return checkpoint_dir


def write_videocon_input_csv(csv_path: Path, rows: list[dict[str, str]]) -> None:
    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["videopath", "caption"])
        writer.writeheader()
        writer.writerows(rows)


def run_pa2_eval(
    output_root: Path,
    videophy_repo: Path,
    videocon_checkpoint: Path,
    venv_python: Path,
    rows: list[dict[str, str]],
) -> Path:
    videocon_checkpoint = ensure_videocon_checkpoint(videocon_checkpoint)
    input_csv = output_root / "videocon_input.csv"
    write_videocon_input_csv(input_csv, rows)

    prepare_cmd = [
        str(venv_python),
        str(videophy_repo / "utils" / "prepare_data.py"),
        "--input_csv",
        str(input_csv),
        "--output_folder",
        str(output_root),
    ]
    subprocess.run(prepare_cmd, check=True, cwd=videophy_repo)

    output_csv = output_root / "videocon_physics_pc_testing.csv"
    if output_csv.exists():
        output_csv.unlink()

    env = os.environ.copy()
    pythonpath_parts = [
        str(videophy_repo),
        str(videophy_repo / "videocon" / "training"),
        str(videophy_repo / "videocon" / "training" / "pipeline_video"),
    ]
    existing_pythonpath = env.get("PYTHONPATH")
    if existing_pythonpath:
        pythonpath_parts.append(existing_pythonpath)
    env["PYTHONPATH"] = ":".join(pythonpath_parts)

    infer_cmd = [
        str(venv_python),
        str(videophy_repo / "videocon" / "training" / "pipeline_video" / "entailment_inference.py"),
        "--input_csv",
        str(output_root / "physics_testing.csv"),
        "--output_csv",
        str(output_csv),
        "--checkpoint",
        str(videocon_checkpoint),
        "--batch_size",
        "4",
    ]
    subprocess.run(infer_cmd, check=True, cwd=videophy_repo, env=env)
    return output_csv


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def read_videocon_csv(path: Path) -> dict[str, float]:
    scores: dict[str, float] = {}
    with path.open() as f:
        reader = csv.reader(f)
        for row in reader:
            if not row:
                continue
            videopath, _caption, score = row
            scores[str(Path(videopath).resolve())] = float(score)
    return scores


def merge_results(
    output_root: Path,
    qwen_jsonl: Path,
    qwen_summary: Path,
    pa2_csv: Path | None,
) -> Path:
    qwen_rows = read_jsonl(qwen_jsonl)
    qwen_summary_data = json.loads(qwen_summary.read_text())
    pa2_scores = read_videocon_csv(pa2_csv) if pa2_csv is not None else {}

    merged_rows = []
    per_run: dict[str, list[dict]] = {}
    for row in qwen_rows:
        pa2 = pa2_scores.get(str(Path(row["video_path"]).resolve()))
        merged = {
            "run": row["run"],
            "sample_id": row["sample_id"],
            "video_path": row["video_path"],
            "instruction": row["instruction"],
            "IF_score": row["IF_score"],
            "IF_reason": row["IF_reason"],
            "PA_I_score": row["PA_score"],
            "PA_I_reason": row["PA_reason"],
            "PA_II_score": pa2,
            "PA_score": ((row["PA_score"] + pa2) / 2.0) if pa2 is not None else None,
        }
        merged_rows.append(merged)
        per_run.setdefault(row["run"], []).append(merged)

    summary: dict[str, dict] = {}
    for run, rows in per_run.items():
        pa2_values = [row["PA_II_score"] for row in rows if row["PA_II_score"] is not None]
        pa_values = [row["PA_score"] for row in rows if row["PA_score"] is not None]
        summary[run] = {
            "n": len(rows),
            "IF": sum(row["IF_score"] for row in rows) / len(rows),
            "PA_I": sum(row["PA_I_score"] for row in rows) / len(rows),
            "PA_II": (sum(pa2_values) / len(pa2_values)) if pa2_values else None,
            "PA": (sum(pa_values) / len(pa_values)) if pa_values else None,
            "qwen_summary": qwen_summary_data.get(run),
        }

    result_path = output_root / "dreamgen_bench_results.json"
    payload = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "rows": merged_rows,
        "summary": summary,
    }
    result_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
    return result_path


def main() -> None:
    args = parse_args()
    configure_hf_env()
    output_root = resolve_output_root(args.output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    runs_dir = output_root / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)

    samples = load_samples(args.dataset_root.resolve(), args.num_samples)
    run_specs = [
        {
            "name": "cosmos_post_trained_base",
            "checkpoint": str(args.base_checkpoint.resolve()),
            "experiment": None,
        },
        {
            "name": "phys_token_iter_000004600",
            "checkpoint": "converted",
            "experiment": args.phys_experiment,
        },
    ]

    write_manifest(output_root, samples, run_specs)

    base_pt_checkpoint = materialize_pt_checkpoint(
        args.base_checkpoint.expanduser().absolute(),
        output_root / "converted" / "cosmos_post_trained_base",
    )
    phys_pt_dir = output_root / "converted" / "phys_token_iter_000004600"
    phys_pt_checkpoint = convert_dcp_to_pt(args.phys_dcp_checkpoint.resolve(), phys_pt_dir)

    if not args.skip_generation:
        run_generation(
            run_dir=runs_dir / "cosmos_post_trained_base",
            checkpoint_path=base_pt_checkpoint,
            experiment=None,
            samples=samples,
        )
        run_generation(
            run_dir=runs_dir / "phys_token_iter_000004600",
            checkpoint_path=phys_pt_checkpoint,
            experiment=args.phys_experiment,
            samples=samples,
        )

    qwen_model = resolve_qwen_model(args.qwen_model)
    sample_ids = [sample.sample_id for sample in samples]
    run_names = [spec["name"] for spec in run_specs]

    qwen_jsonl = output_root / "qwen_if_pa_i.jsonl"
    qwen_summary = output_root / "qwen_if_pa_i_summary.json"
    if not args.skip_qwen:
        qwen_jsonl, qwen_summary = run_qwen_eval(output_root, runs_dir, run_names, sample_ids, qwen_model)

    pa2_csv: Path | None = None
    if not args.skip_pa2:
        venv_python = ensure_videophy_env(args.videophy_repo.resolve(), args.videophy_venv.resolve())
        videocon_rows = []
        for run_name in run_names:
            run_dir = runs_dir / run_name
            for sample in samples:
                videocon_rows.append(
                    {
                        "videopath": str((run_dir / f"{sample.sample_id}.mp4").resolve()),
                        "caption": sample.prompt,
                    }
                )
        pa2_csv = run_pa2_eval(
            output_root=output_root,
            videophy_repo=args.videophy_repo.resolve(),
            videocon_checkpoint=args.videocon_checkpoint.resolve(),
            venv_python=venv_python,
            rows=videocon_rows,
        )

    if qwen_jsonl.exists() and qwen_summary.exists():
        result_path = merge_results(output_root, qwen_jsonl, qwen_summary, pa2_csv)
        print(json.dumps(json.loads(result_path.read_text())["summary"], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    init_environment()
    try:
        main()
    finally:
        cleanup_environment()

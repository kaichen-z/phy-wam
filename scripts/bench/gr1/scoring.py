from __future__ import annotations

import csv
import os
import subprocess
import sys
import tempfile
from pathlib import Path


SCORE_COLUMNS = [
    "row_type",
    "run",
    "sample_id",
    "video_path",
    "instruction",
    "IF_score",
    "PA_I_score",
    "PA_II_score",
    "PA_score",
]


def parse_score_modes(value: str) -> set[str]:
    return set() if value == "none" else {mode.strip() for mode in value.split(",") if mode.strip()}


def resolve_qwen_model(model_root: Path) -> Path:
    model_root = model_root.resolve()
    return model_root if model_root.name != "snapshots" else sorted(p for p in model_root.iterdir() if p.is_dir())[0]


def run_qwen_eval(runs_dir: Path, run_name: str, sample_ids: list[str], qwen_model: Path) -> list[dict[str, str]]:
    with tempfile.TemporaryDirectory(prefix="qwen_if_pa_i_") as tmp_dir:
        csv_path = Path(tmp_dir) / "qwen_if_pa_i.csv"
        subprocess.run(
            [
                sys.executable,
                str(Path(__file__).with_name("eval_gr1_if_pa_qwen.py").resolve()),
                "--model",
                str(qwen_model),
                "--output-root",
                str(runs_dir),
                "--ids",
                *sample_ids,
                "--runs",
                run_name,
                "--out-csv",
                str(csv_path),
            ],
            check=True,
        )
        with csv_path.open(newline="") as f:
            return list(csv.DictReader(f))


def run_videocon_eval(videocon_python: str, videophy_repo: Path, checkpoint: Path, rows: list[dict[str, str]]) -> dict[str, float]:
    with tempfile.TemporaryDirectory(prefix="videocon_pa2_") as tmp_dir:
        tmp_path = Path(tmp_dir)
        input_csv = tmp_path / "videocon_input.csv"
        output_csv = tmp_path / "videocon_physics_pc_testing.csv"
        with input_csv.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["videopath", "caption"])
            writer.writeheader()
            writer.writerows(rows)
        subprocess.run(
            [
                videocon_python,
                str(videophy_repo / "utils" / "prepare_data.py"),
                "--input_csv",
                str(input_csv),
                "--output_folder",
                str(tmp_path),
            ],
            check=True,
            cwd=videophy_repo,
        )
        env = os.environ.copy()
        env["PYTHONPATH"] = ":".join(
            [
                str(videophy_repo),
                str(videophy_repo / "videocon" / "training"),
                str(videophy_repo / "videocon" / "training" / "pipeline_video"),
                env.get("PYTHONPATH", ""),
            ]
        )
        subprocess.run(
            [
                videocon_python,
                str(videophy_repo / "videocon" / "training" / "pipeline_video" / "entailment_inference.py"),
                "--input_csv",
                str(tmp_path / "physics_testing.csv"),
                "--output_csv",
                str(output_csv),
                "--checkpoint",
                str(checkpoint),
                "--batch_size",
                "4",
            ],
            check=True,
            cwd=videophy_repo,
            env=env,
        )
        with output_csv.open() as f:
            return {str(Path(row[0]).resolve()): float(row[2]) for row in csv.reader(f) if row}


def as_float(value) -> float | None:
    return float(value) if value not in (None, "") else None


def as_csv(value):
    return "" if value is None else value


def mean(rows, key: str):
    values = [as_float(row[key]) for row in rows if row[key] != ""]
    return sum(values) / len(values) if values else ""


def write_score_csv(output_root: Path, runs_dir: Path, run_name: str, samples, qwen_rows, pa2_scores) -> Path:
    qwen_by_sample = {(row["run"], row["sample_id"]): row for row in qwen_rows}
    rows = []
    for sample in samples:
        video_path = runs_dir / run_name / f"{sample.sample_id}.mp4"
        qwen_row = qwen_by_sample.get((run_name, sample.sample_id), {})
        if_score = as_float(qwen_row.get("IF_score"))
        pa_i_score = as_float(qwen_row.get("PA_score"))
        pa_ii_score = pa2_scores.get(str(video_path.resolve()))
        pa_score = (pa_i_score + pa_ii_score) / 2 if pa_i_score is not None and pa_ii_score is not None else None
        rows.append(
            {
                "row_type": "sample",
                "run": run_name,
                "sample_id": sample.sample_id,
                "video_path": str(video_path),
                "instruction": qwen_row.get("instruction") or sample.prompt,
                "IF_score": as_csv(if_score),
                "PA_I_score": as_csv(pa_i_score),
                "PA_II_score": as_csv(pa_ii_score),
                "PA_score": as_csv(pa_score),
            }
        )
    rows.append(
        {
            "row_type": "average",
            "run": run_name,
            "sample_id": "__average__",
            "video_path": "",
            "instruction": "",
            "IF_score": mean(rows, "IF_score"),
            "PA_I_score": mean(rows, "PA_I_score"),
            "PA_II_score": mean(rows, "PA_II_score"),
            "PA_score": mean(rows, "PA_score"),
        }
    )
    score_csv = output_root / "dreamgen_bench_scores.csv"
    with score_csv.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=SCORE_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    return score_csv


def run_scores(args, output_root: Path, runs_dir: Path, run_name: str, samples) -> Path | None:
    modes = parse_score_modes(args.score_modes)
    if not modes:
        return None
    sample_ids = [sample.sample_id for sample in samples]
    qwen_rows = run_qwen_eval(runs_dir, run_name, sample_ids, resolve_qwen_model(args.qwen_model)) if "qwen" in modes else []
    pa2_scores = {}
    if "videocon" in modes:
        pa2_scores = run_videocon_eval(
            str(args.videocon_python),
            args.videophy_repo.resolve(),
            args.videocon_checkpoint.resolve(),
            [
                {"videopath": str((runs_dir / run_name / f"{s.sample_id}.mp4").resolve()), "caption": s.prompt}
                for s in samples
            ],
        )
    return write_score_csv(output_root, runs_dir, run_name, samples, qwen_rows, pa2_scores)

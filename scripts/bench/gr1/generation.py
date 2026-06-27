from __future__ import annotations

import gc
import json
from dataclasses import dataclass
from pathlib import Path

import torch
from PIL import Image
from cosmos_oss.init import init_output_dir

from cosmos_predict2._src.imaginaire.utils.easy_io import easy_io
from cosmos_predict2._src.imaginaire.visualize.video import save_img_or_video
from cosmos_predict2._src.predict2.inference.video2world import Video2WorldInference, resize_input


RESOLUTION = "432,768"
NUM_OUTPUT_FRAMES = 93
GUIDANCE = 7
SEED = 0
FPS = 20
NUM_LATENT_CONDITIONAL_FRAMES = 2
WINDOW_START_FRAME = 16


@dataclass(frozen=True)
class Sample:
    sample_id: str
    numeric_id: int
    video_path: Path
    meta_path: Path
    prompt: str
    sam3_text_prompts: str
    sam3_confidence_threshold: float


def load_samples(dataset_root: Path, limit: int) -> list[Sample]:
    videos = sorted((dataset_root / "videos").glob("*.mp4"), key=lambda path: int(path.stem))
    sam3_entries = json.loads((dataset_root / "sam3_prompt_manifest.json").read_text()).get("entries")
    samples = []
    for video_path in videos[:limit]:
        meta_path = dataset_root / "metas" / f"{video_path.stem}.txt"
        sam3_entry = sam3_entries[video_path.stem]
        samples.append(
            Sample(
                sample_id=f"gr1_{int(video_path.stem):04d}",
                numeric_id=int(video_path.stem),
                video_path=video_path.resolve(),
                meta_path=meta_path.resolve(),
                prompt=meta_path.read_text().strip(),
                sam3_text_prompts=json.dumps(sam3_entry["prompt_groups"], ensure_ascii=True),
                sam3_confidence_threshold=float(sam3_entry["threshold"]),
            )
        )
    return samples


def parse_resolution(resolution: str) -> tuple[int, int]:
    height, width = (int(value) for value in resolution.split(","))
    return height, width


def build_start_condition_inputs(video_path: Path, resolution: str, num_video_frames: int) -> tuple[torch.Tensor, Image.Image]:
    video_frames, _ = easy_io.load(str(video_path))
    window_frames = video_frames[WINDOW_START_FRAME: WINDOW_START_FRAME + num_video_frames]
    phys_input_image = Image.fromarray(window_frames[0]).convert("RGB")
    condition_video = torch.from_numpy(window_frames).permute(0, 3, 1, 2).to(torch.uint8)
    condition_video = resize_input(condition_video, parse_resolution(resolution))
    return condition_video.unsqueeze(0).permute(0, 2, 1, 3, 4), phys_input_image


def run_generation(run_dir: Path, checkpoint_path: Path, experiment: str | None, samples: list[Sample]) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    init_output_dir(run_dir, profile=False)
    pipe = Video2WorldInference(
        experiment_name=experiment,
        ckpt_path=str(checkpoint_path.resolve()),
        s3_credential_path="",
    )
    try:
        model_required_frames = pipe.model.tokenizer.get_pixel_num_frames(pipe.model.config.state_t)
        for sample in samples:
            output_path = run_dir / sample.sample_id
            condition_video, phys_input_image = build_start_condition_inputs(
                sample.video_path, RESOLUTION, model_required_frames
            )
            output_path.with_suffix(".json").write_text(
                json.dumps(
                    {
                        "prompt": sample.prompt,
                        "fps": FPS,
                        "window_start_frame": WINDOW_START_FRAME,
                        "num_latent_conditional_frames": NUM_LATENT_CONDITIONAL_FRAMES,
                        "sam3_text_prompts": json.loads(sample.sam3_text_prompts),
                        "sam3_confidence_threshold": sample.sam3_confidence_threshold,
                    },
                    indent=2,
                    ensure_ascii=False,
                )
                + "\n"
            )
            video = pipe.generate_vid2world(
                prompt=sample.prompt,
                input_path=condition_video,
                guidance=GUIDANCE,
                num_video_frames=NUM_OUTPUT_FRAMES,
                num_latent_conditional_frames=NUM_LATENT_CONDITIONAL_FRAMES,
                resolution=RESOLUTION,
                seed=SEED,
                phys_input_image=phys_input_image,
                fps=FPS,
                sam3_text_prompts=sample.sam3_text_prompts,
                sam3_confidence_threshold=sample.sam3_confidence_threshold,
            )
            save_img_or_video((1.0 + video[0]) / 2, str(output_path), fps=FPS)
    finally:
        del pipe
        gc.collect()
        torch.cuda.empty_cache()

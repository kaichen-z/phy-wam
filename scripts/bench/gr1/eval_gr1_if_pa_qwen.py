#!/usr/bin/env python3
"""Evaluate GR1 generated videos with Qwen2.5-VL for IF and PA-I."""

from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path

import torch
from qwen_vl_utils import process_vision_info
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration


IF_PROMPT = """You are evaluating a generated robot manipulation video.

Instruction:
{instruction}

Metric: Instruction Following (IF).
Score 1 if the video clearly follows the instruction, including the requested hand if visible, target object, source location, destination location, and pick/place action. Score 0 if any key part is missing, wrong, or unclear.

Reply with JSON only: {{"score": 0 or 1, "reason": "short reason"}}"""


PA_PROMPT = """The video shows a robot arm completing a specific task. Does the video show good physics dynamics and showcase a good alignment with the physical world? Please be a strict judge. If it breaks the laws of physics, please answer 0. Answer 0 for No or 1 for Yes. Reply only 0 or 1."""

CSV_FIELDS = ["run", "sample_id", "video_path", "instruction", "IF_score", "IF_reason", "PA_score", "PA_reason"]


def parse_score(text: str) -> tuple[int, str]:
    match = re.search(r"\{.*\}", text, flags=re.S)
    payload = match.group(0) if match else text
    try:
        data = json.loads(payload)
        score = int(data["score"])
        reason = str(data.get("reason", "")).strip()
    except Exception:
        score_match = re.search(r"\b([01])\b", text)
        score = int(score_match.group(1)) if score_match else 0
        reason = text.strip()
    return 1 if score else 0, reason


def parse_binary_first_char(text: str) -> tuple[int, str]:
    raw = text.strip()
    return (1 if raw and raw[0] == "1" else 0), raw


def ask(model, processor, video_path: Path, question: str, fps: float | None, max_pixels: int | None, max_new_tokens: int) -> str:
    video_item = {"type": "video", "video": str(video_path)}
    if fps is not None:
        video_item["fps"] = fps
    if max_pixels is not None:
        video_item["max_pixels"] = max_pixels
    messages = [{"role": "user", "content": [video_item, {"type": "text", "text": question}]}]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    image_inputs, video_inputs = process_vision_info(messages)
    inputs = processor(text=[text], images=image_inputs, videos=video_inputs, padding=True, return_tensors="pt").to(model.device)
    with torch.inference_mode():
        generated = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    trimmed = [out[len(inp) :] for inp, out in zip(inputs.input_ids, generated)]
    return processor.batch_decode(trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen2.5-VL-7B-Instruct")
    parser.add_argument("--output-root", default="/workspace/outputs/bench_gr1_92")
    parser.add_argument("--ids", nargs="+", required=True)
    parser.add_argument("--runs", nargs="+", default=["gr1_checkpoint"])
    parser.add_argument("--out-csv", required=True)
    parser.add_argument("--fps", type=float, default=1.0)
    parser.add_argument("--max-pixels", type=int, default=360 * 640)
    args = parser.parse_args()

    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(args.model, torch_dtype=torch.bfloat16, device_map="auto")
    processor = AutoProcessor.from_pretrained(args.model)

    output_root = Path(args.output_root)
    csv_path = Path(args.out_csv)
    csv_path.parent.mkdir(parents=True, exist_ok=True)

    with csv_path.open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=CSV_FIELDS)
        writer.writeheader()
        for run in args.runs:
            run_dir = output_root / run
            for sample_id in args.ids:
                video_path = run_dir / f"{sample_id}.mp4"
                prompt_path = run_dir / f"{sample_id}.json"
                instruction = json.loads(prompt_path.read_text())["prompt"]
                result = {"run": run, "sample_id": sample_id, "video_path": str(video_path), "instruction": instruction}
                for metric, template in [("IF", IF_PROMPT), ("PA", PA_PROMPT)]:
                    answer = ask(
                        model,
                        processor,
                        video_path,
                        template.format(instruction=instruction) if "{instruction}" in template else template,
                        None if metric == "PA" else args.fps,
                        None if metric == "PA" else args.max_pixels,
                        4 if metric == "PA" else 160,
                    )
                    score, reason = parse_binary_first_char(answer) if metric == "PA" else parse_score(answer)
                    result[f"{metric}_score"] = score
                    result[f"{metric}_reason"] = reason
                    print(f"{run}\t{sample_id}\t{metric}\t{score}\t{reason}", flush=True)
                writer.writerow(result)
                out.flush()
    print(f"Wrote Qwen IF/PA-I scores to {csv_path}", flush=True)


if __name__ == "__main__":
    main()

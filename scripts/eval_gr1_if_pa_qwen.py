#!/usr/bin/env python3
"""Evaluate GR1 generated videos with Qwen2.5-VL for IF and PA."""

from __future__ import annotations

import argparse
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


PA_PROMPT = """You are evaluating a generated robot manipulation video.

Instruction:
{instruction}

Metric: Physical Alignment (PA).
Score 1 if the video is physically plausible and temporally coherent: the hand contacts and moves the object realistically, the object does not teleport or deform unnaturally, and the scene geometry/contact dynamics are believable. Score 0 otherwise.

Reply with JSON only: {{"score": 0 or 1, "reason": "short reason"}}"""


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


def ask(model, processor, video_path: Path, question: str, fps: float, max_pixels: int) -> str:
    messages = [
        {
            "role": "user",
            "content": [
                {
                    "type": "video",
                    "video": str(video_path),
                    "fps": fps,
                    "max_pixels": max_pixels,
                },
                {"type": "text", "text": question},
            ],
        }
    ]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    image_inputs, video_inputs = process_vision_info(messages)
    inputs = processor(
        text=[text],
        images=image_inputs,
        videos=video_inputs,
        padding=True,
        return_tensors="pt",
    ).to(model.device)
    with torch.inference_mode():
        generated = model.generate(**inputs, max_new_tokens=160, do_sample=False)
    trimmed = [out[len(inp) :] for inp, out in zip(inputs.input_ids, generated)]
    return processor.batch_decode(trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]


def load_prompt(json_path: Path) -> str:
    with json_path.open() as f:
        data = json.load(f)
    return data["prompt"]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen2.5-VL-7B-Instruct")
    parser.add_argument("--output-root", default="/workspace/outputs/bench_gr1_92")
    parser.add_argument("--ids", nargs="+", required=True)
    parser.add_argument("--runs", nargs="+", default=["baseline_iter2300", "phystoken_iter2300"])
    parser.add_argument("--out-jsonl", required=True)
    parser.add_argument("--out-summary", required=True)
    parser.add_argument("--fps", type=float, default=1.0)
    parser.add_argument("--max-pixels", type=int, default=360 * 640)
    args = parser.parse_args()

    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        args.model,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )
    processor = AutoProcessor.from_pretrained(args.model)

    output_root = Path(args.output_root)
    jsonl_path = Path(args.out_jsonl)
    summary_path = Path(args.out_summary)
    jsonl_path.parent.mkdir(parents=True, exist_ok=True)

    rows = []
    with jsonl_path.open("w") as out:
        for run in args.runs:
            run_dir = output_root / run
            for sample_id in args.ids:
                video_path = run_dir / f"{sample_id}.mp4"
                prompt_path = run_dir / f"{sample_id}.json"
                instruction = load_prompt(prompt_path)
                result = {
                    "run": run,
                    "sample_id": sample_id,
                    "video_path": str(video_path),
                    "instruction": instruction,
                }
                for metric, template in [("IF", IF_PROMPT), ("PA", PA_PROMPT)]:
                    answer = ask(
                        model,
                        processor,
                        video_path,
                        template.format(instruction=instruction),
                        args.fps,
                        args.max_pixels,
                    )
                    score, reason = parse_score(answer)
                    result[f"{metric}_score"] = score
                    result[f"{metric}_reason"] = reason
                    result[f"{metric}_raw"] = answer
                    print(f"{run}\t{sample_id}\t{metric}\t{score}\t{reason}", flush=True)
                rows.append(result)
                out.write(json.dumps(result, ensure_ascii=False) + "\n")
                out.flush()

    summary = {}
    for run in args.runs:
        run_rows = [row for row in rows if row["run"] == run]
        summary[run] = {
            "n": len(run_rows),
            "IF": sum(row["IF_score"] for row in run_rows) / len(run_rows),
            "PA": sum(row["PA_score"] for row in run_rows) / len(run_rows),
            "IF_sum": sum(row["IF_score"] for row in run_rows),
            "PA_sum": sum(row["PA_score"] for row in run_rows),
        }
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()

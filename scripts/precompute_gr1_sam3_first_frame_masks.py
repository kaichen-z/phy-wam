"""Build the GR1 SAM3 prompt/threshold manifest and optional visual QA artifacts.

This script is the only place that understands GR1 task-prompt wording for SAM3:
it extracts the grasped object and placement target, expands specific aliases, filters broad
category prompts such as "vegetable" and "fruit", and optionally searches over confidence
threshold candidates. The training/inference path remains simpler: it reads the resulting
``manifest.json`` and runs SAM3 online in-process from the raw first frame.

Typical usage inside the ``cosmos`` container:

    python scripts/precompute_gr1_sam3_first_frame_masks.py \
        --dataset-dir datasets/benchmark_train/gr1 \
        --output-dir outputs/sam3_gr1_first_frame_masks_curated \
        --confidence-thresholds 0.3,0.5 \
        --overwrite

The saved mask/cutout/preview files are for manual QA only. Training consumes only each entry's
``prompt_groups`` and ``threshold`` fields.
"""

import argparse
import csv
import json
import re
from pathlib import Path

import torch
from PIL import Image, ImageDraw

from cosmos_predict2._src.predict2.text_encoders.phys_token_encoder import (
    PhysTokenEncoderConfig,
    Sam3ForegroundSegmenter,
)


DEFAULT_STATIC_SAM3_PROMPT = "object"
DEFAULT_GR1_DROP_DESTINATION_PHRASES = (
    "table",
    "wooden table",
    "tan table",
    "white table",
)
DEFAULT_GR1_SLOT_ALIASES = (
    "wire basket=>basket",
    "wire fruit basket=>basket",
    "banana=>yellow banana",
    "green grapes=>grapes",
    "purple grapes=>grapes",
    "yellow mango=>mango",
    "pink peach=>peach",
    "green avocado=>avocado",
    "tangerine=>orange",
    "green leafy vegetable=>leafy vegetable",
    "corn=>yellow corn",
    "clear orange cup=>transparent cup|orange cup|cup|glass",
    "green cup=>cup",
    "orange glass=>glass|cup",
    "white circular mat=>mat",
    "small teal plate=>teal plate|plate",
    "pale turquoise plate=>plate",
    "teal plate=>plate",
    "cyan plate=>plate",
    "grey plate=>plate",
    "rubik s cube=>cube",
    "ruik s cube=>rubik s cube|cube",
)
DEFAULT_NOUN_PHRASE_DROP_PHRASES = ("task",)
DEFAULT_NOUN_PHRASE_ALIASES = ("wire basket=>basket",)
BROAD_CATEGORY_PROMPTS = {"vegetable", "fruit"}


def parse_sample_ids(sample_ids: str | None) -> set[str] | None:
    if not sample_ids:
        return None
    ids = {sample_id.strip() for sample_id in sample_ids.split(",")}
    return {sample_id for sample_id in ids if sample_id}


def parse_confidence_thresholds(args: argparse.Namespace) -> list[float]:
    """Return the threshold candidates evaluated by this script.

    ``--confidence-threshold`` keeps the cheap single-threshold workflow. ``--confidence-thresholds``
    enables offline search without adding threshold-search logic to the online encoder.
    """

    if not args.confidence_thresholds:
        return [float(args.confidence_threshold)]
    thresholds = [
        float(item.strip())
        for item in args.confidence_thresholds.split(",")
        if item.strip()
    ]
    if not thresholds:
        raise RuntimeError(
            "--confidence-thresholds did not contain any numeric values."
        )
    return thresholds


def clean_gr1_slot_phrase(raw_phrase: str) -> str | None:
    phrase = raw_phrase.lower().replace("'s", " s")
    phrase = re.sub(r"[^a-z0-9\s-]", " ", phrase)
    phrase = re.sub(r"\s+", " ", phrase).strip(" -")
    phrase = re.sub(r"^(?:the|a|an)\s+", "", phrase)
    if not phrase or len(phrase) < 2:
        return None
    return phrase


def clean_gr1_destination_object(raw_phrase: str) -> str | None:
    """Collapse placement-location wording to the object that should be segmented.

    GR1 prompts often say "bottom level of wire basket" or
    "small cyan plate on the right side of the table". SAM3 should see the placement object
    ("wire basket", "small cyan plate"), not the spatial qualifier.
    """

    phrase = clean_gr1_slot_phrase(raw_phrase)
    if phrase is None:
        return None

    phrase = re.sub(
        r"\s+(?:at|on|in)\s+(?:the\s+)?"
        r"(?:left|right|center|middle|top|bottom|upper|lower)\s+"
        r"(?:side\s+)?(?:of\s+)?(?:the\s+)?table(?:\s+.*)?$",
        "",
        phrase,
    )
    phrase = re.sub(r"^(?:to|into|onto|on|in|inside|at)\s+", "", phrase)
    while True:
        previous = phrase
        phrase = re.sub(
            r"^(?:top|bottom|middle|center|left|right|upper|lower)\s+"
            r"(?:level|tier|side)\s+of\s+",
            "",
            phrase,
        )
        phrase = re.sub(
            r"^(?:top|bottom|middle|center|left|right|upper|lower)\s+of\s+",
            "",
            phrase,
        )
        phrase = re.sub(
            r"^(?:inside|outside|center|middle|top|bottom|left|right|upper|lower)\s+",
            "",
            phrase,
        )
        if phrase == previous:
            break

    if " of " in phrase:
        left, right = phrase.split(" of ", 1)
        spatial_words = {
            "top",
            "bottom",
            "middle",
            "center",
            "left",
            "right",
            "side",
            "level",
            "tier",
            "upper",
            "lower",
            "inside",
            "outside",
            "the",
            "a",
            "an",
        }
        if set(left.split()).issubset(spatial_words):
            phrase = right

    return clean_gr1_slot_phrase(phrase)


def extract_gr1_action_slots(text: str) -> dict[str, str | None]:
    """Extract hand, grasped object, source, and placement target from a GR1 prompt."""

    text = re.sub(r"\s+", " ", text.strip())
    if not text:
        return {
            "hand": None,
            "picked_object": None,
            "source": None,
            "destination": None,
        }

    hand = None
    action_clause = text
    use_match = re.search(r"\buse\s+(.+?)\s+to\s+(.+)$", text, re.IGNORECASE)
    if use_match:
        hand = clean_gr1_slot_phrase(use_match.group(1))
        action_clause = use_match.group(2)

    action_match = re.search(
        r"\b(?:pick up|pick|grab|move|place|put|take|lift)\s+(.+?)"
        r"(?=\s+(?:from|to|into|onto|on|in|at|with)\b|[.!?;,]|$)",
        action_clause,
        re.IGNORECASE,
    )
    picked_object = (
        clean_gr1_slot_phrase(action_match.group(1)) if action_match else None
    )

    source_match = re.search(
        r"\bfrom\s+(.+?)(?=\s+(?:to|into|onto)\b|[.!?;,]|$)",
        action_clause,
        re.IGNORECASE,
    )
    source = clean_gr1_slot_phrase(source_match.group(1)) if source_match else None

    destination_match = re.search(
        r"\b(?:to|into|onto)\s+(.+?)(?=[.!?;,]|$)",
        action_clause,
        re.IGNORECASE,
    )
    if destination_match is None and action_match is not None:
        destination_match = re.search(
            r"\b(?:on|in|inside|at)\s+(.+?)(?=[.!?;,]|$)",
            action_clause[action_match.end() :],
            re.IGNORECASE,
        )
    destination = (
        clean_gr1_destination_object(destination_match.group(1))
        if destination_match
        else None
    )

    return {
        "hand": hand,
        "picked_object": picked_object,
        "source": source,
        "destination": destination,
    }


def dedupe_prompt_group(prompts: list[str]) -> list[str]:
    deduped = []
    seen = set()
    for prompt in prompts:
        prompt = prompt.strip()
        if not prompt or prompt in seen or prompt in BROAD_CATEGORY_PROMPTS:
            continue
        seen.add(prompt)
        deduped.append(prompt)
    return deduped


def prompt_group_with_aliases(
    prompt: str | None, alias_rules: tuple[str, ...]
) -> list[str]:
    if not prompt:
        return []
    prompts = [prompt]
    for alias_rule in alias_rules:
        if "=>" not in alias_rule:
            continue
        source, aliases = alias_rule.split("=>", 1)
        source = clean_gr1_slot_phrase(source) or ""
        if not source or source not in prompt:
            continue
        for alias in aliases.split("|"):
            alias = clean_gr1_slot_phrase(alias)
            if alias:
                prompts.append(alias)
    return dedupe_prompt_group(prompts)


def is_dropped_gr1_destination(
    phrase: str | None, drop_phrases: tuple[str, ...]
) -> bool:
    if not phrase:
        return False
    normalized = clean_gr1_slot_phrase(phrase)
    if not normalized:
        return False
    return any(
        normalized == dropped
        for dropped in (
            clean_gr1_slot_phrase(drop_phrase) for drop_phrase in drop_phrases
        )
        if dropped
    )


def build_gr1_action_slot_prompt_groups(
    text: str,
    *,
    include_robot_arm: bool = False,
    include_hand: bool = False,
    include_source: bool = False,
    include_destination: bool = True,
    slot_aliases: tuple[str, ...] = DEFAULT_GR1_SLOT_ALIASES,
    drop_destination_phrases: tuple[str, ...] = DEFAULT_GR1_DROP_DESTINATION_PHRASES,
) -> list[list[str]]:
    """Build SAM3 prompt groups from the two target slots we care about.

    The default intentionally keeps the grasped object and placement target only. Robot-arm prompts
    can be manually enabled for diagnostics, but they are not part of the default training manifest.
    """

    slots = extract_gr1_action_slots(text)
    prompt_groups = []

    if include_robot_arm:
        prompt_groups.append(["robot arm"])
    if include_hand and slots["hand"]:
        prompt_groups.append([slots["hand"]])
    if slots["picked_object"]:
        prompt_groups.append(
            prompt_group_with_aliases(slots["picked_object"], slot_aliases)
        )
    if include_source and slots["source"]:
        prompt_groups.append([slots["source"]])
    if (
        include_destination
        and slots["destination"]
        and not is_dropped_gr1_destination(
            slots["destination"], drop_destination_phrases
        )
    ):
        prompt_groups.append(
            prompt_group_with_aliases(slots["destination"], slot_aliases)
        )

    return [group for group in prompt_groups if group]


def clean_sam3_noun_phrase(raw_phrase: str) -> str | None:
    phrase = raw_phrase.lower()
    phrase = re.sub(r"[^a-z0-9\s-]", " ", phrase)
    phrase = re.sub(
        r"^(?:use|using|pick up|picking up|pick|picking|grab|grabbing|"
        r"move|moving|place|placing|put|putting|take|taking|lift|lifting)\s+",
        "",
        phrase,
    )
    phrase = re.sub(r"^(?:the|a|an)\s+", "", phrase)
    phrase = re.sub(r"\s+", " ", phrase).strip(" -")
    if not phrase or len(phrase) < 2 or phrase in BROAD_CATEGORY_PROMPTS:
        return None
    return phrase


def extract_sam3_noun_phrases(
    text: str,
    *,
    max_phrases: int = 8,
    aliases: tuple[str, ...] = DEFAULT_NOUN_PHRASE_ALIASES,
    drop_phrases: tuple[str, ...] = DEFAULT_NOUN_PHRASE_DROP_PHRASES,
) -> list[str]:
    """Legacy broad noun-phrase extractor retained for QA comparisons.

    The default manifest mode is ``gr1_action_slots``. This fallback is useful for robustness
    experiments, but it is intentionally script-only and never runs in the online encoder.
    """

    text = re.sub(r"\s+", " ", text.strip())
    if not text:
        return []

    patterns = (
        r"\b(?:the|a|an)\s+(.+?)\s+(?:is|are|was|were)\b",
        r"\bperform(?:ing)?\s+(.+?)(?=[.!?;,]|$)",
        r"\buse\s+(.+?)(?=\s+to\s+\w|[.!?;,]|$)",
        r"\b(?:pick up|pick|grab|move|place|put|take|lift)\s+(.+?)"
        r"(?=\s+(?:from|to|into|onto|on|in|at|with|towards?|under|over|near|"
        r"beside|inside|outside)\b|[.!?;,]|$)",
        r"\b(?:from|to|into|onto|on|in|at|with|near|inside|outside)\s+(.+?)"
        r"(?=\s+(?:from|to|into|onto|on|in|at|with|near|inside|outside)\b|[.!?;,]|$)",
    )

    phrases: list[str] = []
    seen: set[str] = set()
    drops = {phrase.lower() for phrase in drop_phrases}

    def add_phrase(raw_phrase: str) -> None:
        phrase = clean_sam3_noun_phrase(raw_phrase)
        if phrase is None or phrase in drops or phrase in seen:
            return
        seen.add(phrase)
        phrases.append(phrase)

    for pattern in patterns:
        for match in re.finditer(pattern, text, flags=re.IGNORECASE):
            add_phrase(match.group(1))

    for alias_rule in aliases:
        if "=>" not in alias_rule:
            continue
        source, alias = alias_rule.split("=>", 1)
        source = source.strip().lower()
        if source and any(source in phrase for phrase in phrases):
            for alias_prompt in alias.split("|"):
                add_phrase(alias_prompt)

    return phrases[:max_phrases]


def build_sam3_text_prompt_groups(
    caption: str,
    *,
    text_prompt_mode: str = "gr1_action_slots",
    static_prompt: str = DEFAULT_STATIC_SAM3_PROMPT,
    include_robot_arm: bool = False,
    include_hand: bool = False,
    include_source: bool = False,
    include_destination: bool = True,
) -> list[list[str]]:
    if text_prompt_mode == "static":
        return [[static_prompt]]
    if text_prompt_mode == "gr1_action_slots":
        prompt_groups = build_gr1_action_slot_prompt_groups(
            caption,
            include_robot_arm=include_robot_arm,
            include_hand=include_hand,
            include_source=include_source,
            include_destination=include_destination,
        )
        return prompt_groups or [[static_prompt]]
    if text_prompt_mode == "caption_noun_phrases":
        phrases = extract_sam3_noun_phrases(caption)
        return [[phrase] for phrase in phrases] or [[static_prompt]]
    raise RuntimeError(
        f"Unsupported text_prompt_mode={text_prompt_mode!r}; "
        "expected static, gr1_action_slots, or caption_noun_phrases."
    )


def read_first_frame(video_path: Path) -> Image.Image:
    try:
        from decord import VideoReader, cpu
    except Exception as exc:
        raise RuntimeError(
            "Reading videos requires decord in the current Python environment."
        ) from exc

    return Image.fromarray(VideoReader(str(video_path), ctx=cpu(0))[0].asnumpy())


def normalize_masks(masks: torch.Tensor | None) -> torch.Tensor | None:
    if masks is None or masks.numel() == 0:
        return None
    masks = masks.detach().cpu()
    if masks.ndim == 4 and masks.shape[1] == 1:
        masks = masks[:, 0]
    if masks.ndim != 3:
        raise RuntimeError(
            f"SAM3 masks must have shape [N, H, W] or [N, 1, H, W], got {tuple(masks.shape)}"
        )
    return masks.to(dtype=torch.bool)


def select_mask(
    masks: torch.Tensor | None, scores: torch.Tensor | None, selection: str
) -> torch.Tensor | None:
    masks = normalize_masks(masks)
    if masks is None:
        return None
    if selection == "union":
        return masks.any(dim=0)
    if selection == "largest":
        areas = masks.flatten(1).sum(dim=1)
        return masks[int(torch.argmax(areas).item())]
    if selection == "highest_score":
        if scores is None or scores.numel() == 0:
            raise RuntimeError(
                "mask_selection='highest_score' requires non-empty SAM3 scores."
            )
        return masks[int(torch.argmax(scores.detach().cpu()).item())]
    raise RuntimeError(f"Unsupported mask selection: {selection}")


def mask_to_image(
    mask: torch.Tensor | None, image_size: tuple[int, int]
) -> Image.Image:
    if mask is None or not bool(mask.any()):
        return Image.new("L", image_size, 0)
    mask_image = Image.fromarray((mask.numpy().astype("uint8")) * 255, mode="L")
    if mask_image.size != image_size:
        mask_image = mask_image.resize(image_size, Image.NEAREST)
    return mask_image


def apply_mask(
    image: Image.Image, mask_image: Image.Image, background_color: tuple[int, int, int]
) -> Image.Image:
    background = Image.new("RGB", image.size, background_color)
    return Image.composite(image.convert("RGB"), background, mask_image)


def save_preview(
    image: Image.Image,
    mask_image: Image.Image,
    cutout: Image.Image,
    title: str,
    path: Path,
) -> None:
    width, height = image.size
    panel_width = 320
    panel_height = max(1, round(height * panel_width / width))
    text_height = 48
    canvas = Image.new("RGB", (panel_width * 3, panel_height + text_height), "white")
    draw = ImageDraw.Draw(canvas)
    draw.text((4, 4), title[:150], fill=(0, 0, 0))
    canvas.paste(
        image.resize((panel_width, panel_height), Image.BILINEAR).convert("RGB"),
        (0, text_height),
    )
    canvas.paste(
        mask_image.resize((panel_width, panel_height), Image.NEAREST).convert("RGB"),
        (panel_width, text_height),
    )
    canvas.paste(
        cutout.resize((panel_width, panel_height), Image.BILINEAR).convert("RGB"),
        (panel_width * 2, text_height),
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path, quality=92)


def save_contact_sheet(rows: list[dict], path: Path, max_rows: int) -> None:
    rows = [row for row in rows if row.get("preview_path")][:max_rows]
    if not rows:
        return
    images = [Image.open(row["preview_path"]).convert("RGB") for row in rows]
    width = max(image.width for image in images)
    height = max(image.height for image in images)
    sheet = Image.new("RGB", (width, height * len(images)), "white")
    for idx, image in enumerate(images):
        if image.size != (width, height):
            image = image.resize((width, height), Image.BILINEAR)
        sheet.paste(image, (0, idx * height))
    path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(path, quality=90)


def set_segmenter_confidence_threshold(
    segmenter: Sam3ForegroundSegmenter, confidence_threshold: float
) -> float | None:
    previous_confidence_threshold = getattr(
        segmenter.processor, "confidence_threshold", None
    )
    if hasattr(segmenter.processor, "set_confidence_threshold"):
        segmenter.processor.set_confidence_threshold(float(confidence_threshold))
    else:
        segmenter.processor.confidence_threshold = float(confidence_threshold)
    return previous_confidence_threshold


def restore_segmenter_confidence_threshold(
    segmenter: Sam3ForegroundSegmenter, previous_confidence_threshold: float | None
) -> None:
    if previous_confidence_threshold is None:
        return
    if hasattr(segmenter.processor, "set_confidence_threshold"):
        segmenter.processor.set_confidence_threshold(previous_confidence_threshold)
    else:
        segmenter.processor.confidence_threshold = previous_confidence_threshold


def run_sam3_on_prompt_groups(
    segmenter: Sam3ForegroundSegmenter,
    image: Image.Image,
    prompt_groups: list[list[str]],
    confidence_threshold: float,
) -> tuple[torch.Tensor | None, torch.Tensor | None, list[str], int]:
    mask_outputs = []
    score_outputs = []
    chosen_prompts = []

    previous_confidence_threshold = set_segmenter_confidence_threshold(
        segmenter, confidence_threshold
    )
    try:
        with segmenter.context:
            state = segmenter.processor.set_image(image)
            for prompt_group in prompt_groups:
                for prompt in prompt_group:
                    output = segmenter.processor.set_text_prompt(
                        state=state, prompt=prompt
                    )
                    masks = output.get("masks")
                    scores = output.get("scores")
                    if masks is not None and masks.numel() > 0:
                        mask_outputs.append(masks)
                        if scores is not None and scores.numel() > 0:
                            score_outputs.append(scores)
                        chosen_prompts.append(prompt)
                        break
    finally:
        restore_segmenter_confidence_threshold(segmenter, previous_confidence_threshold)

    masks = torch.cat(mask_outputs, dim=0) if mask_outputs else None
    scores = torch.cat(score_outputs, dim=0) if score_outputs else None
    mask_count = int(masks.shape[0]) if masks is not None else 0
    return masks, scores, chosen_prompts, mask_count


def evaluate_threshold_candidate(
    segmenter: Sam3ForegroundSegmenter,
    image: Image.Image,
    prompt_groups: list[list[str]],
    *,
    confidence_threshold: float,
    mask_selection: str,
) -> dict:
    masks, scores, chosen_prompts, mask_count = run_sam3_on_prompt_groups(
        segmenter,
        image,
        prompt_groups,
        confidence_threshold=confidence_threshold,
    )
    selected_mask = select_mask(masks, scores, mask_selection)
    coverage = (
        float(selected_mask.float().mean().item())
        if selected_mask is not None and bool(selected_mask.any())
        else 0.0
    )
    return {
        "threshold": float(confidence_threshold),
        "selected_mask": selected_mask,
        "coverage": coverage,
        "status": "ok" if coverage > 0.0 else "no_mask",
        "mask_count": mask_count,
        "chosen_prompts": chosen_prompts,
    }


def choose_threshold_trial(
    trials: list[dict],
    *,
    low_coverage_threshold: float,
    high_coverage_threshold: float,
) -> dict:
    """Pick one threshold trial for the manifest.

    First prefer masks whose coverage falls inside the QA band. If no candidate lands inside the
    band, pick the non-empty mask closest to the band; otherwise return the first no-mask trial so
    the row can be inspected manually.
    """

    for trial in trials:
        if (
            trial["status"] == "ok"
            and low_coverage_threshold <= trial["coverage"] <= high_coverage_threshold
        ):
            return trial

    ok_trials = [trial for trial in trials if trial["status"] == "ok"]
    if ok_trials:
        return min(
            ok_trials,
            key=lambda trial: min(
                abs(trial["coverage"] - low_coverage_threshold),
                abs(trial["coverage"] - high_coverage_threshold),
            ),
        )
    return trials[0]


def aggregate_rows(
    rows: list[dict],
    *,
    low_coverage_threshold: float,
    high_coverage_threshold: float,
) -> dict:
    ok_rows = [row for row in rows if row["status"] == "ok"]
    coverages = [float(row["coverage"]) for row in ok_rows]
    return {
        "total_rows": len(rows),
        "ok": len(ok_rows),
        "no_mask": sum(row["status"] == "no_mask" for row in rows),
        "error": sum(row["status"] == "error" for row in rows),
        "skipped_existing": sum(row["status"] == "skipped_existing" for row in rows),
        "coverage_min": min(coverages) if coverages else None,
        "coverage_max": max(coverages) if coverages else None,
        "coverage_mean": sum(coverages) / len(coverages) if coverages else None,
        "no_mask_ids": [row["sample_id"] for row in rows if row["status"] == "no_mask"],
        "low_coverage_ids": [
            row["sample_id"]
            for row in ok_rows
            if float(row["coverage"]) < low_coverage_threshold
        ],
        "high_coverage_ids": [
            row["sample_id"]
            for row in ok_rows
            if float(row["coverage"]) > high_coverage_threshold
        ],
    }


def build_manifest(rows: list[dict], output_dir: Path) -> dict:
    entries = {}
    for row in rows:
        if row["status"] != "ok":
            continue
        entries[row["sample_id"]] = {
            "sample_id": row["sample_id"],
            "status": row["status"],
            "threshold": float(row["threshold"]),
            "prompt_groups": json.loads(row["prompt_groups"]),
            "chosen_prompts": [
                prompt.strip()
                for prompt in row["chosen_prompts"].split("|")
                if prompt.strip()
            ],
            "coverage": float(row["coverage"]),
            "mask_count": int(row["mask_count"]),
            "video_path": row["video_path"],
            "mask_path": row["mask_path"],
            "cutout_path": row["cutout_path"],
            "preview_path": row["preview_path"],
        }
    return {
        "version": 1,
        "description": (
            "Validated GR1 SAM3 prompt groups and confidence thresholds. Mask/cutout paths are "
            "QA artifacts; training still runs SAM3 online in-process."
        ),
        "output_dir": str(output_dir),
        "entries": entries,
    }


def precompute_masks(args: argparse.Namespace) -> dict:
    dataset_dir = Path(args.dataset_dir)
    videos_dir = dataset_dir / "videos"
    metas_dir = dataset_dir / "metas"
    if not videos_dir.is_dir():
        raise FileNotFoundError(f"GR1 videos directory not found: {videos_dir}")
    if not metas_dir.is_dir():
        raise FileNotFoundError(f"GR1 metas directory not found: {metas_dir}")

    output_dir = Path(args.output_dir)
    masks_dir = output_dir / "masks"
    cutouts_dir = output_dir / "cutouts"
    previews_dir = output_dir / "previews"
    originals_dir = output_dir / "originals"
    for directory in (masks_dir, cutouts_dir, previews_dir):
        directory.mkdir(parents=True, exist_ok=True)
    if args.save_originals:
        originals_dir.mkdir(parents=True, exist_ok=True)

    config = PhysTokenEncoderConfig()
    config.sam3_confidence_threshold = args.confidence_threshold
    config.sam3_mask_selection = args.mask_selection
    config.sam3_fail_open = False
    if args.sam3_checkpoint_path is not None:
        config.sam3_checkpoint_path = args.sam3_checkpoint_path
    if args.sam3_repo_path is not None:
        config.sam3_repo_path = args.sam3_repo_path

    confidence_thresholds = parse_confidence_thresholds(args)
    segmenter = Sam3ForegroundSegmenter(config, device=args.device)
    sample_ids = parse_sample_ids(args.sample_ids)

    video_paths = sorted(videos_dir.glob("*.mp4"), key=lambda path: int(path.stem))
    if sample_ids is not None:
        video_paths = [path for path in video_paths if path.stem in sample_ids]
    if args.limit is not None:
        video_paths = video_paths[: args.limit]
    if not video_paths:
        raise RuntimeError(f"No videos selected under {videos_dir}")

    rows = []
    for idx, video_path in enumerate(video_paths, start=1):
        sample_id = video_path.stem
        meta_path = metas_dir / f"{sample_id}.txt"
        mask_path = masks_dir / f"{int(sample_id):03d}_mask.png"
        cutout_path = cutouts_dir / f"{int(sample_id):03d}_cutout.png"
        preview_path = previews_dir / f"{int(sample_id):03d}_preview.jpg"
        original_path = originals_dir / f"{int(sample_id):03d}_frame0.jpg"
        row = {
            "sample_id": sample_id,
            "status": "unknown",
            "threshold": args.confidence_threshold,
            "coverage": 0.0,
            "mask_count": 0,
            "chosen_prompts": "",
            "prompt_groups": "",
            "threshold_trials": "",
            "caption": "",
            "video_path": str(video_path),
            "mask_path": "",
            "cutout_path": "",
            "preview_path": "",
            "error": "",
        }

        try:
            if not meta_path.exists():
                raise FileNotFoundError(f"Missing prompt meta: {meta_path}")
            caption = meta_path.read_text(encoding="utf-8").strip()
            prompt_groups = build_sam3_text_prompt_groups(
                caption,
                text_prompt_mode=args.text_prompt_mode,
                static_prompt=args.static_prompt,
                include_robot_arm=args.include_robot_arm,
                include_hand=args.include_hand,
                include_source=args.include_source,
                include_destination=not args.exclude_destination,
            )
            row["caption"] = caption
            row["prompt_groups"] = json.dumps(prompt_groups, ensure_ascii=True)

            if mask_path.exists() and cutout_path.exists() and not args.overwrite:
                row["status"] = "skipped_existing"
                row["mask_path"] = str(mask_path)
                row["cutout_path"] = str(cutout_path)
                rows.append(row)
                continue

            image = read_first_frame(video_path).convert("RGB")
            trials = [
                evaluate_threshold_candidate(
                    segmenter,
                    image,
                    prompt_groups,
                    confidence_threshold=confidence_threshold,
                    mask_selection=args.mask_selection,
                )
                for confidence_threshold in confidence_thresholds
            ]
            chosen_trial = choose_threshold_trial(
                trials,
                low_coverage_threshold=args.low_coverage_threshold,
                high_coverage_threshold=args.high_coverage_threshold,
            )
            selected_mask = chosen_trial["selected_mask"]
            mask_image = mask_to_image(selected_mask, image.size)
            cutout = apply_mask(image, mask_image, tuple(config.sam3_background_color))

            if selected_mask is None or not bool(selected_mask.any()):
                row["status"] = "no_mask"
            else:
                row["status"] = "ok"
                row["coverage"] = float(chosen_trial["coverage"])
                mask_image.save(mask_path)
                cutout.save(cutout_path)
                row["mask_path"] = str(mask_path)
                row["cutout_path"] = str(cutout_path)
                if args.save_originals:
                    image.save(original_path, quality=95)

            row["threshold"] = float(chosen_trial["threshold"])
            row["mask_count"] = int(chosen_trial["mask_count"])
            row["chosen_prompts"] = " | ".join(chosen_trial["chosen_prompts"])
            row["threshold_trials"] = json.dumps(
                [
                    {
                        "threshold": trial["threshold"],
                        "status": trial["status"],
                        "coverage": trial["coverage"],
                        "mask_count": trial["mask_count"],
                        "chosen_prompts": trial["chosen_prompts"],
                    }
                    for trial in trials
                ],
                ensure_ascii=True,
            )
            save_preview(
                image,
                mask_image,
                cutout,
                (
                    f"id={sample_id} status={row['status']} "
                    f"thr={float(row['threshold']):.3f} cov={float(row['coverage']):.4f} "
                    f"chosen={row['chosen_prompts']}"
                ),
                preview_path,
            )
            row["preview_path"] = str(preview_path)
        except Exception as exc:
            row["status"] = "error"
            row["error"] = repr(exc)
        rows.append(row)

        if idx % args.progress_interval == 0 or idx == len(video_paths):
            print(f"processed {idx}/{len(video_paths)}", flush=True)

    summary_csv = output_dir / "summary.csv"
    summary_json = output_dir / "summary.json"
    aggregate_json = output_dir / "aggregate.json"
    manifest_json = output_dir / "manifest.json"
    fieldnames = [
        "sample_id",
        "status",
        "threshold",
        "coverage",
        "mask_count",
        "chosen_prompts",
        "prompt_groups",
        "threshold_trials",
        "caption",
        "video_path",
        "mask_path",
        "cutout_path",
        "preview_path",
        "error",
    ]
    with summary_csv.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    summary_json.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    manifest_json.write_text(
        json.dumps(build_manifest(rows, output_dir), indent=2), encoding="utf-8"
    )

    aggregate = aggregate_rows(
        rows,
        low_coverage_threshold=args.low_coverage_threshold,
        high_coverage_threshold=args.high_coverage_threshold,
    )
    aggregate.update(
        {
            "dataset_dir": str(dataset_dir),
            "output_dir": str(output_dir),
            "confidence_threshold": args.confidence_threshold,
            "confidence_thresholds": confidence_thresholds,
            "mask_selection": args.mask_selection,
            "summary_csv": str(summary_csv),
            "summary_json": str(summary_json),
            "manifest_json": str(manifest_json),
        }
    )
    aggregate_json.write_text(json.dumps(aggregate, indent=2), encoding="utf-8")

    save_contact_sheet(
        [row for row in rows if row["status"] == "no_mask"],
        output_dir / "no_mask_contact.jpg",
        args.contact_sheet_max_rows,
    )
    save_contact_sheet(
        [
            row
            for row in rows
            if row["status"] == "ok"
            and float(row["coverage"]) < args.low_coverage_threshold
        ],
        output_dir / "low_coverage_contact.jpg",
        args.contact_sheet_max_rows,
    )
    save_contact_sheet(
        [
            row
            for row in rows
            if row["status"] == "ok"
            and float(row["coverage"]) > args.high_coverage_threshold
        ],
        output_dir / "high_coverage_contact.jpg",
        args.contact_sheet_max_rows,
    )
    return aggregate


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Generate GR1 SAM3 prompt/threshold manifests and optional first-frame QA masks."
        )
    )
    parser.add_argument("--dataset-dir", default="datasets/benchmark_train/gr1")
    parser.add_argument(
        "--output-dir", default="outputs/sam3_gr1_first_frame_masks_curated"
    )
    parser.add_argument(
        "--confidence-threshold",
        type=float,
        default=0.3,
        help="Single SAM3 confidence threshold used when --confidence-thresholds is omitted.",
    )
    parser.add_argument(
        "--confidence-thresholds",
        default=None,
        help=(
            "Comma-separated threshold candidates to search offline, for example '0.3,0.5'. "
            "The chosen value is written to manifest.json."
        ),
    )
    parser.add_argument(
        "--mask-selection",
        choices=sorted(Sam3ForegroundSegmenter.VALID_MASK_SELECTIONS),
        default="union",
    )
    parser.add_argument(
        "--text-prompt-mode",
        choices=("gr1_action_slots", "caption_noun_phrases", "static"),
        default="gr1_action_slots",
    )
    parser.add_argument(
        "--static-prompt",
        default=DEFAULT_STATIC_SAM3_PROMPT,
        help="Fallback prompt for --text-prompt-mode=static or parser failures.",
    )
    parser.add_argument(
        "--include-robot-arm",
        action="store_true",
        help="Add 'robot arm' as an extra prompt group for diagnostics.",
    )
    parser.add_argument(
        "--include-hand",
        action="store_true",
        help="Add the parsed hand phrase as an extra prompt group for diagnostics.",
    )
    parser.add_argument(
        "--include-source",
        action="store_true",
        help="Add the parsed source phrase as an extra prompt group for diagnostics.",
    )
    parser.add_argument(
        "--exclude-destination",
        action="store_true",
        help="Drop the parsed placement target and segment only the grasped object.",
    )
    parser.add_argument("--sample-ids", default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--save-originals", action="store_true")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--sam3-repo-path", default=None)
    parser.add_argument("--sam3-checkpoint-path", default=None)
    parser.add_argument("--low-coverage-threshold", type=float, default=0.01)
    parser.add_argument("--high-coverage-threshold", type=float, default=0.2)
    parser.add_argument("--contact-sheet-max-rows", type=int, default=24)
    parser.add_argument("--progress-interval", type=int, default=10)
    return parser.parse_args()


def main() -> None:
    aggregate = precompute_masks(parse_args())
    print(json.dumps(aggregate, indent=2))


if __name__ == "__main__":
    main()

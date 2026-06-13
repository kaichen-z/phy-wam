import argparse
import json
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-dir", required=True)
    parser.add_argument("--modelpath", required=True)
    parser.add_argument("--prompt-path", default="third_party/PhysX-Omni/dataset/example_64_finetune_rle.txt")
    parser.add_argument("--cache-dir", default="phys_cache")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def load_first_frame(video_path: Path):
    from decord import VideoReader, cpu
    from PIL import Image

    reader = VideoReader(str(video_path), ctx=cpu(0), num_threads=2)
    frame = reader[0].asnumpy()
    del reader
    return Image.fromarray(frame).resize((512, 512), Image.LANCZOS).convert("RGB")


def build_full_sequence_attention_mask(inputs, sequences):
    import torch

    attention_mask = inputs.get("attention_mask")
    if attention_mask is None:
        return torch.ones(sequences.shape, dtype=torch.long, device=sequences.device)
    attention_mask = attention_mask.to(device=sequences.device)
    if attention_mask.shape[0] != sequences.shape[0]:
        raise RuntimeError(
            "PhysToken cache attention mask batch mismatch: "
            f"attention_mask has batch={attention_mask.shape[0]}, sequences has batch={sequences.shape[0]}"
        )
    if attention_mask.shape[1] > sequences.shape[1]:
        raise RuntimeError(
            "PhysToken cache attention mask length exceeds full sequence length: "
            f"attention_mask has length={attention_mask.shape[1]}, sequences has length={sequences.shape[1]}"
        )
    generated_len = sequences.shape[1] - attention_mask.shape[1]
    if generated_len == 0:
        return attention_mask
    generated_mask = torch.ones(
        (attention_mask.shape[0], generated_len),
        dtype=attention_mask.dtype,
        device=attention_mask.device,
    )
    return torch.cat([attention_mask, generated_mask], dim=1)


def _forward_full_sequence_hidden_states(model, inputs, sequences, input_len: int):
    """Run a single full-sequence forward pass and return ``outputs.hidden_states``.

    ``outputs.hidden_states`` is a tuple of length ``num_hidden_layers + 1`` because the
    Qwen2.5-VL text stack prepends the embedding-layer output at index 0 followed by one
    entry per decoder layer. For Qwen2.5-VL-7B that is ``1 + 28 = 29`` tensors, each shaped
    ``(batch, full_seq_len, hidden_size)``.
    """
    import torch

    # The downstream GR00T LoRA PhysToken path intentionally keeps variable-length
    # caches unpadded and uses batch_size=1.
    if sequences.shape[0] != 1:
        raise RuntimeError(f"PhysToken cache expects batch_size=1, got {sequences.shape[0]}")
    if input_len > sequences.shape[1]:
        raise RuntimeError(
            "PhysToken cache input length exceeds full sequence length: "
            f"input_len={input_len}, sequences length={sequences.shape[1]}"
        )

    sequences = sequences.to(device=inputs["input_ids"].device)
    forward_inputs = dict(inputs)
    forward_inputs["input_ids"] = sequences
    forward_inputs["attention_mask"] = build_full_sequence_attention_mask(inputs, sequences)
    with torch.inference_mode():
        outputs = model(**forward_inputs, output_hidden_states=True, return_dict=True)
    return outputs.hidden_states


def extract_generated_all_layer_hidden_states(model, inputs, sequences, input_len: int):
    """Generated-span hidden states stacked over all decoder layers.

    Returns a tensor shaped ``(num_decoder_layers, T_gen, hidden_size)``. The embedding-layer
    output (``hidden_states[0]``) is intentionally excluded, so for Qwen2.5-VL-7B the leading
    dimension is ``28``.
    """
    import torch

    hidden_states = _forward_full_sequence_hidden_states(model, inputs, sequences, input_len)
    # Drop the embedding layer at index 0, keep the per-decoder-layer outputs, then slice the
    # generated span. Stack on a new leading layer dimension.
    decoder_layer_states = hidden_states[1:]
    return torch.stack(decoder_layer_states, dim=0)[:, 0, input_len:, :]


def build_messages(image, prompt: str):
    return [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": prompt},
            ],
        }
    ]


def generate_cache(model, processor, image, prompt: str):
    import torch
    from qwen_vl_utils import process_vision_info

    messages = build_messages(image, prompt)
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    image_inputs, video_inputs = process_vision_info(messages)
    inputs = processor(
        text=[text],
        images=image_inputs,
        videos=video_inputs,
        padding=True,
        return_tensors="pt",
    ).to(model.device)
    input_len = inputs.input_ids.shape[1]
    with torch.inference_mode():
        outputs = model.generate(
            **inputs,
            do_sample=False,
            temperature=0,
            max_length=32768,
            return_dict_in_generate=True,
        )
    generated_token_ids = outputs.sequences[0, input_len:].detach().cpu()
    # Single full-sequence forward pass: stack hidden states over all decoder layers
    # (embedding layer excluded), shape (num_decoder_layers, T_gen, hidden_size).
    decoder_states_all_layers = extract_generated_all_layer_hidden_states(
        model,
        inputs,
        outputs.sequences,
        input_len,
    ).detach().cpu()
    if decoder_states_all_layers.shape[1] != generated_token_ids.shape[0]:
        raise RuntimeError(
            "PhysToken cache shape mismatch: "
            f"decoder_states_all_layers has T_gen={decoder_states_all_layers.shape[1]}, "
            f"generated_token_ids has T_gen={generated_token_ids.shape[0]}"
        )
    generated_text = processor.batch_decode(
        [generated_token_ids],
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )[0]
    return decoder_states_all_layers, generated_token_ids, generated_text


def main():
    args = parse_args()

    import torch
    from transformers import AutoConfig, AutoProcessor, Qwen2_5_VLForConditionalGeneration

    dataset_dir = Path(args.dataset_dir)
    cache_dir = Path(args.cache_dir)
    if not cache_dir.is_absolute():
        cache_dir = dataset_dir / cache_dir
    cache_dir.mkdir(parents=True, exist_ok=True)
    failed_path = dataset_dir / "phys_cache_failed.jsonl"
    prompt = Path(args.prompt_path).read_text(encoding="utf-8")

    config = AutoConfig.from_pretrained(args.modelpath)
    text_config = getattr(config, "text_config", config)
    print(f"PhysX-Omni/Qwen hidden_size: {text_config.hidden_size}")

    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        args.modelpath,
        torch_dtype=torch.bfloat16,
        attn_implementation="flash_attention_2",
        device_map="auto",
    )
    model.eval()
    processor = AutoProcessor.from_pretrained(args.modelpath)

    attempted = 0
    cached = 0
    skipped_existing = 0
    failed = 0
    video_paths = sorted((dataset_dir / "videos").glob("*.mp4"))
    with failed_path.open("a", encoding="utf-8") as failed_file:
        for video_path in video_paths:
            basename = video_path.stem
            cache_path = cache_dir / f"{basename}.pt"
            if cache_path.exists() and not args.overwrite:
                skipped_existing += 1
                continue
            if args.limit is not None and attempted >= args.limit:
                break
            attempted += 1
            try:
                image = load_first_frame(video_path)
                decoder_states_all_layers, generated_token_ids, generated_text = generate_cache(
                    model, processor, image, prompt
                )
                torch.save(
                    {
                        "decoder_states_all_layers": decoder_states_all_layers,
                        "generated_token_ids": generated_token_ids,
                        "generated_text": generated_text,
                        "frame_index": 0,
                        "source_video": str(video_path.relative_to(dataset_dir)),
                    },
                    cache_path,
                )
                cached += 1
            except Exception as exc:
                failed += 1
                failed_file.write(json.dumps({"video": str(video_path), "error": str(exc)}) + "\n")
                failed_file.flush()

    print(f"processed: {attempted}")
    print(f"cached: {cached}")
    print(f"skipped_existing: {skipped_existing}")
    print(f"failed: {failed}")


if __name__ == "__main__":
    main()

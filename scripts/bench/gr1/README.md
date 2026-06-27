# GR1 DreamGen Bench

This directory contains the GR1 DreamGen Bench generation and optional scoring
scripts. The main entry evaluates one checkpoint at a time.

## Files

- `run_gr1_dreamgen_bench.py`: main entrypoint.
- `generation.py`: sample loading and video generation.
- `scoring.py`: Qwen / VideoCon scoring orchestration and final CSV writing.
- `eval_gr1_if_pa_qwen.py`: standalone Qwen IF / PA-I subprocess script.
- `merge_gr1_checkpoint.py`: standalone DCP-to-`.pt` checkpoint merge script.

## Basic Usage

Default behavior generates videos only and does not calculate scores:

```bash
python scripts/bench/gr1/run_gr1_dreamgen_bench.py \
  --checkpoint-path outputs/imaginaire_phys_token_gpu1/cosmos_predict_v2p5/lora/2b_groot_gr1_480_phys_token/checkpoints/iter_000004600 \
  --run-name phys_token_iter_000004600 \
  --experiment predict2_lora_training_2b_groot_gr1_480_phys_token \
  --dataset-root datasets/benchmark_train/gr1 \
  --num-samples 5 \
  --output-root outputs/gr1_dreamgen_eval_example
```

If `--output-root` is omitted, outputs are written under
`outputs/gr1_dreamgen_eval_<timestamp>/`.

Use `--skip-generation` to score videos that already exist under
`<output-root>/runs/<run-name>/`.

## Checkpoints

`--checkpoint-path` is the only model-weight input.

If the path points to a distributed checkpoint directory, the main script calls
`merge_gr1_checkpoint.py` and writes:

```text
<output-root>/merged_checkpoints/<run-name>/model.pt
```

Merge behavior:

- regular `net.*` weights are used by default.
- pass `--merge-ema` to use `net_ema.*` weights, rewritten to `net.*`.
- non-EMA auxiliary weights such as `phys_token_resampler.*` are preserved.
- the output dtype is inferred from the dominant floating-point dtype in the
  selected weights.
- only one merged `.pt` is produced; the script no longer writes fp16, bf16, and
  fp32 variants.
- pass `--overwrite-merged-checkpoint` to rebuild an existing merged file.

If `--checkpoint-path` already points to a merged single-file `.pt`, pass:

```bash
--checkpoint-is-merged
```

The merge script can also be run directly:

```bash
python scripts/bench/gr1/merge_gr1_checkpoint.py \
  --checkpoint-path outputs/.../checkpoints/iter_000004600 \
  --output-path outputs/.../model.pt
```

## Generation Protocol

Generation is fixed to the current GR1 bench protocol:

- resolution: `432,768`
- output frames: `93`
- guidance: `7`
- seed: `0`
- output fps: `20`
- negative prompt: `Video2WorldInference` default negative prompt
- latent conditional frames: `2`
- condition window: 93 frames starting at input frame `16`
- PhysToken visual input: raw first frame of that condition window
- PhysToken SAM3 prompts: sample-level prompt groups and threshold from
  `datasets/benchmark_train/gr1/sam3_prompt_manifest.json`

Each sample writes:

```text
<output-root>/runs/<run-name>/<sample-id>.mp4
<output-root>/runs/<run-name>/<sample-id>.json
```

The JSON sidecar records only:

- `prompt`
- `fps`
- `window_start_frame`
- `num_latent_conditional_frames`
- `sam3_text_prompts`
- `sam3_confidence_threshold`

The script does not save `config.yaml`.

## Scoring

Scoring is disabled by default:

```bash
--score-modes none
```

Available modes:

- `qwen`: IF and PA-I with Qwen.
- `videocon`: PA-II with VideoCon.
- `qwen,videocon`: full scoring.

When any scoring mode is enabled, the main script writes exactly one final CSV:

```text
<output-root>/dreamgen_bench_scores.csv
```

Columns:

```text
row_type,run,sample_id,video_path,instruction,IF_score,PA_I_score,PA_II_score,PA_score
```

Rows include one `row_type=sample` row per sample and one
`row_type=average` row with `sample_id=__average__`.

`PA_score` is calculated only when both PA-I and PA-II are available:

```text
PA_score = (PA_I_score + PA_II_score) / 2
```

## Qwen IF / PA-I

The Qwen child script can be run independently:

```bash
python scripts/bench/gr1/eval_gr1_if_pa_qwen.py \
  --model Qwen/Qwen2.5-VL-7B-Instruct \
  --output-root outputs/gr1_dreamgen_eval_example/runs \
  --ids gr1_0001 gr1_0002 \
  --runs phys_token_iter_000004600 \
  --out-csv outputs/gr1_dreamgen_eval_example/qwen_if_pa_i.csv
```

The child CSV contains:

```text
run,sample_id,video_path,instruction,IF_score,IF_reason,PA_score,PA_reason
```

Raw model responses are not written.

## VideoCon PA-II

VideoCon scoring only calls an already prepared VideoCon environment. It does
not create a venv, install dependencies, or download checkpoints.

Required when `videocon` is enabled:

```bash
--videocon-python /path/to/python
--videophy-repo /tmp/videophy
--videocon-checkpoint .cache/videocon_physics_hf
```

Intermediate VideoCon inputs and outputs are created in temporary directories
and are not preserved in the final output root.

## Output Layout

For an unmerged DCP checkpoint:

```text
<output-root>/
|-- merged_checkpoints/<run-name>/model.pt
|-- runs/<run-name>/<sample-id>.mp4
|-- runs/<run-name>/<sample-id>.json
`-- dreamgen_bench_scores.csv   # only when scoring is enabled
```

For `--checkpoint-is-merged`, `merged_checkpoints/` is not created.

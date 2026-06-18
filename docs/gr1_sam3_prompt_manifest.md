# GR1 SAM3 Prompt Manifest

PhysX-Omni expects an object-level image. For GR1 PhysToken training, SAM3 still runs online
in-process from the raw first frame, but the SAM3 prompt groups and confidence threshold are
prepared offline in a manifest.

## Generate

Run inside the `cosmos` container after preparing `third_party/sam3/` and the SAM3 checkpoint:

```bash
python scripts/precompute_gr1_sam3_first_frame_masks.py \
  --dataset-dir datasets/benchmark_train/gr1 \
  --output-dir outputs/sam3_gr1_first_frame_masks_curated \
  --confidence-thresholds 0.3,0.5 \
  --overwrite
```

`--confidence-threshold` runs a single threshold. `--confidence-thresholds` evaluates candidates
offline and writes the selected threshold per sample. The script also saves masks, cutouts, previews,
and contact sheets for QA.

## Prompt Policy

The default `gr1_action_slots` mode extracts the grasped object and placement target from the GR1
task prompt. For example:

```text
The robot arm is performing a task. Use the right hand to pick up green bok choy from tan table right side to bottom level of wire basket.
```

produces:

```json
[["green bok choy"], ["wire basket", "basket"]]
```

Broad category prompts such as `vegetable` and `fruit` are intentionally filtered so they do not
pull SAM3 toward the wrong object.

## Training Consumption

`VideoDataset(..., sam3_prompt_manifest_path=...)` reads only:

- `prompt_groups`
- `threshold`

The dataset emits these as `sam3_text_prompts` and `sam3_confidence_threshold` together with the raw
`phys_input_image`. The model passes them to `PhysTokenEncoder.compute_phys_decoder_states_online`,
which runs SAM3 online in-process. Training does not read the manifest's `mask_path`, `cutout_path`,
or `preview_path`; those fields are only for audit and manual correction.

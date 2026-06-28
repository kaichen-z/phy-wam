# Cosmos Predict2.5 Post-Training

Terms used when planning and running Cosmos Predict2.5 post-training workflows in this repository.

## Language

**GR1-100**:
A public GR1 robot video dataset for DreamGen-style post-training; use the current Hugging Face repository identifier `nvidia/PhysicalAI-Robotics-GR00T-GR1` when downloading it.
_Avoid_: `nvidia/GR1-100` as a repository identifier

**Derived GR1 LoRA Experiment**:
A local Hydra experiment that combines the public GR1-100 DreamGen dataloader with LoRA settings aligned to the Hugging Face/NVIDIA robot video fine-tuning blog.
_Avoid_: Official GR1 LoRA config

**Blog-Aligned GR1 LoRA Experiment**:
The selected derived GR1 LoRA experiment implemented as a separate Hydra experiment file instead of modifying the existing GR1 or Nemo LoRA recipes.
_Avoid_: In-place GR1 LoRA variant

**Post-Trained Starting Checkpoint**:
The Cosmos Predict2.5-2B base checkpoint used as the starting point for blog-aligned GR1 LoRA and PhysToken-only GR1 runs.
_Avoid_: Pre-trained starting checkpoint

**Fixed Two-Frame Conditioning**:
A video continuation training setup where the first two frames are treated as conditioning context and the model learns to generate the remaining frames.
_Avoid_: Mixed conditional-frame training

**PhysOmni Decoder-State Tokens**:
Implicit physical-prior tokens taken from PhysX-Omni's Qwen-VL decoder-layer hidden states over the generated physical-description span before it becomes text; `PhysToken` is the accepted shorthand. The offline cache stores the full stack of 28 decoder-layer states.
_Avoid_: PhysOmni JSON tokens, explicit physical-attribute tokens, parsed PhysOmni fields, final-layer-only cache contracts

**PhysX-Omni VLM**:
The vision-language model used by PhysX-Omni to produce simulation-oriented physical descriptions from images; for this project it is the PhysX-Omni fine-tuned Qwen2.5-VL-7B-Instruct model.
_Avoid_: Reason1, T5, the Cosmos video DiT, the PhysToken resampler

**Base Qwen VLM**:
The unfine-tuned Qwen2.5-VL-7B-Instruct model used as the weight-source baseline when comparing PhysToken behavior against the PhysX-Omni VLM.
_Avoid_: PhysX-Omni VLM, Reason1, generic Qwen path

**Phys Decoder States**:
The raw cached Qwen-VL decoder-layer generated-token states loaded from the offline PhysToken cache before resampling; use the dataset field name `phys_decoder_states_all_layers`. This is the full decoder-layer stack with shape `(num_decoder_layers, T_gen, hidden_size)`, sourced from the cache key `decoder_states_all_layers`.
_Avoid_: phys_tokens for raw cached states, PhysOmni JSON fields, embedding-layer states, single-final-layer tensors, `phys_decoder_states`

**All-Layer Phys Decoder States**:
The full stack of Qwen-VL decoder-layer hidden states for the generated PhysToken span, stored in the offline cache under the key `decoder_states_all_layers` with shape `(num_decoder_layers, T_gen, hidden_size)` (28 layers for Qwen2.5-VL-7B). The embedding-layer output (`hidden_states[0]`) is intentionally excluded, so the leading dimension is the 28 decoder layers. Caches that only contain the old single-layer key `decoder_states` are invalid and must be regenerated.
_Avoid_: stacking the embedding layer, treating the layer dimension as a batch dimension, accepting single-layer fallback caches

**Reason1 Text Embeddings**:
The Cosmos language-conditioning embeddings produced by the Reason1 text encoder for captions or robot instructions; in the full-concat path they are the raw cross-attention context consumed by Predict2.5 before projection into the DiT hidden width.
_Avoid_: PhysTokens, generated physical-description tokens, the video DiT itself, T5 embeddings

**Online GR1 Reason1 Encoding**:
The canonical GR1 text-conditioning path computes Reason1 Text Embeddings online from each sample's caption text at runtime through the Cosmos text encoder.
_Avoid_: frame-derived Reason1 conditions, offline GR1 Reason1 caching as the default path

**Offline GR1 Reason1 Embedding Cache**:
A local optimization artifact containing one `.pt` file per video under `datasets/benchmark_train/gr1/reason1_embeddings`. Each cache file provides `t5_text_embeddings` for the matching video stem so a derived GR1 experiment can skip Online GR1 Reason1 Encoding.
_Avoid_: the canonical GR1 text-conditioning path, frame-aligned Reason1 state caches, a single monolithic GR1 embedding file

**PhysToken Injection**:
The conditioning pattern that augments Cosmos raw cross-attention context with resampled PhysTokens before the DiT forward pass. For the GR1 / Reason1 full-concat path, the raw 100352-wide cross-attention space is the full concatenation of 28 Qwen2.5-VL decoder-layer states at hidden size 3584, so the resampler outputs 64 matching-width tokens before the network's existing `crossattn_proj` projects the combined context to the DiT hidden width.
_Avoid_: variable-length PhysToken injection, learnable gate, self-attention KV injection, explicit JSON conditioning, appending 1024-wide PhysTokens after `crossattn_proj`

**Skipped PhysToken Injection**:
A no-mask conditioning outcome where the current sample does not append any PhysToken tokens at all, so the cross-attention context stays as pure Reason1 text embeddings for that forward pass.
_Avoid_: zero PhysToken injection, raw-image fallback, feeding zero decoder states through the resampler

**In-Process Online PhysToken Encoding**:
The canonical GR1 PhysToken path computes Phys Decoder States online inside the training model process instead of reading an Offline PhysToken Cache or delegating to a separate service.
_Avoid_: offline PhysToken caching as the default path, out-of-process PhysToken services

**Window-First-Frame PhysToken Input**:
The image evidence for In-Process Online PhysToken Encoding is the raw first frame of the sampled training video window before Cosmos video resizing.
_Avoid_: the whole-video first frame, resized Cosmos training frames as the canonical PhysToken image source

**Legacy PhysToken Semantics**:
The online GR1 PhysToken path preserves the existing PhysX-Omni conditioning semantics: use the same prompt template and deterministic generation flow, then extract all-layer decoder states from the generated span.
_Avoid_: changing the PhysToken prompt, changing the generation policy, or redefining PhysToken semantics while fixing the cache design

**Canonical GR1 PhysToken Experiments**:
The existing GR1 PhysToken training entry points remain the canonical experiment names even after the training path is switched back to online Reason1 and online PhysToken computation.
_Avoid_: introducing parallel `*_online_*` canonical experiment names for the same GR1 training path

**Single-Sample GR1 PhysToken Batch**:
The GR1 PhysToken training path remains constrained to `batch_size=1` during the online-encoding migration so the system does not introduce new raw-image padding or batching contracts at the same time.
_Avoid_: treating multi-sample raw-frame batching as part of the phase-A migration

**Online-Only PhysToken Core**:
When `use_phys_token=True`, the core model path requires in-process online PhysToken encoding and does not keep a legacy `phys_decoder_states_all_layers` input mode.
_Avoid_: silent fallback to offline PhysToken tensors, dual-mode core semantics during the migration

**Default PhysToken Encoder Resources**:
The canonical online GR1 PhysToken path loads the vendored PhysX-Omni resources by default from `third_party/PhysX-Omni/pretrain` and `third_party/PhysX-Omni/dataset/example_64_finetune_rle.txt`.
_Avoid_: requiring ad-hoc CLI-only PhysToken model and prompt paths for the canonical GR1 path

**Base-Qwen PhysToken Ablation**:
A non-canonical PhysToken experiment variant that keeps the online PhysToken path, SAM3 preprocessing, prompt template, and generated-state extraction unchanged while swapping the PhysToken encoder weights from the PhysX-Omni VLM to the Base Qwen VLM.
_Avoid_: changing PhysToken semantics, SAM3-off ablation, Reason1 ablation

**ResNet PhysToken Ablation**:
A non-canonical segmentation-conditioning experiment that keeps the SAM3 background-removed RGB image input used by the VLM-based PhysToken path, but replaces the PhysX-Omni/Base-Qwen VLM encoder with a frozen pretrained torchvision ResNet-18 image encoder.
_Avoid_: binary mask-only conditioning, RGB+mask four-channel conditioning, treating ResNet features as PhysX/Base-Qwen decoder-state evidence

**PhysToken Resampler Branch**:
The trainable conditioning branch that turns PhysToken decoder-state evidence into fixed-length PhysTokens for injection while leaving the Cosmos video generator outside the branch boundary.
_Avoid_: PhysToken LoRA branch, Cosmos LoRA, the Cosmos video DiT, PhysToken Injection

**ResNet Token Resampler**:
The trainable conditioning branch that turns foreground-focused ResNet visual tokens into a fixed-length sequence appended to the projected Cosmos cross-attention context.
_Avoid_: PhysToken Resampler Branch, pseudo-Qwen decoder states, raw cross-attention-space projection

**PhysToken-Only Training**:
A post-training strategy that optimizes only the PhysToken Resampler Branch while keeping the Cosmos video generator frozen; Cosmos LoRA/DoRA adapters are not created for this strategy, and PhysToken Injection keeps the existing raw cross-attention-space path.
_Avoid_: PhysToken LoRA training, joint PhysToken/Cosmos LoRA training, Cosmos LoRA fine-tuning

**PhysToken-Only No-Mask Step Skip**:
During PhysToken-Only Training, a sample with no usable SAM3 foreground mask does not contribute a training update for that step because there is no remaining trainable PhysToken path once PhysToken Injection is skipped.
_Avoid_: forcing pure Reason1 fallback to update the frozen Cosmos path, zero PhysToken injection, raw-image fallback

**Offline PhysToken Cache**:
The dataset artifact containing Phys Decoder States produced by running PhysX-Omni basic-info generation outside the Cosmos LoRA training loop. Each `.pt` file stores `decoder_states_all_layers` only: all 28 decoder layers with shape `(num_decoder_layers, T_gen, hidden_size)`, embedding layer excluded, for the generated span.
_Avoid_: Online PhysX-Omni inference inside the Cosmos training loop, cached JSON attributes, prompt/input decoder states, single-layer-only caches as a supported contract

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

**Phys Decoder States**:
The raw cached Qwen-VL decoder-layer generated-token states loaded from the offline PhysToken cache before resampling; use the dataset field name `phys_decoder_states_all_layers`. This is the full decoder-layer stack with shape `(num_decoder_layers, T_gen, hidden_size)`, sourced from the cache key `decoder_states_all_layers`.
_Avoid_: phys_tokens for raw cached states, PhysOmni JSON fields, embedding-layer states, single-final-layer tensors, `phys_decoder_states`

**All-Layer Phys Decoder States**:
The full stack of Qwen-VL decoder-layer hidden states for the generated PhysToken span, stored in the offline cache under the key `decoder_states_all_layers` with shape `(num_decoder_layers, T_gen, hidden_size)` (28 layers for Qwen2.5-VL-7B). The embedding-layer output (`hidden_states[0]`) is intentionally excluded, so the leading dimension is the 28 decoder layers. Caches that only contain the old single-layer key `decoder_states` are invalid and must be regenerated.
_Avoid_: stacking the embedding layer, treating the layer dimension as a batch dimension, accepting single-layer fallback caches

**Reason1 Text Embeddings**:
The Cosmos language-conditioning embeddings produced by the Reason1 text encoder for captions or robot instructions; in the full-concat path they are the raw cross-attention context consumed by Predict2.5 before projection into the DiT hidden width.
_Avoid_: PhysTokens, generated physical-description tokens, the video DiT itself, T5 embeddings

**Offline GR1 Reason1 Embedding Cache**:
The default GR1 training artifact containing one `.pt` file per video under `datasets/benchmark_train/gr1/reason1_embeddings`. Each cache file provides `t5_text_embeddings` for the matching video stem, so GR1 LoRA experiments skip online Reason1/Qwen text encoding during every training step.
_Avoid_: online Reason1 text encoding as the default GR1 training path, per-run temporary embeddings, a single monolithic GR1 embedding file

**PhysToken Injection**:
The conditioning pattern that augments Cosmos raw cross-attention context with resampled PhysTokens before the DiT forward pass. For the GR1 / Reason1 full-concat path, the raw 100352-wide cross-attention space is the full concatenation of 28 Qwen2.5-VL decoder-layer states at hidden size 3584, so the resampler outputs 64 matching-width tokens before the network's existing `crossattn_proj` projects the combined context to the DiT hidden width.
_Avoid_: variable-length PhysToken injection, learnable gate, self-attention KV injection, explicit JSON conditioning, appending 1024-wide PhysTokens after `crossattn_proj`

**PhysToken Resampler Branch**:
The trainable conditioning branch that turns PhysToken decoder-state evidence into fixed-length PhysTokens for injection while leaving the Cosmos video generator outside the branch boundary.
_Avoid_: PhysToken LoRA branch, Cosmos LoRA, the Cosmos video DiT, PhysToken Injection

**PhysToken-Only Training**:
A post-training strategy that optimizes only the PhysToken Resampler Branch while keeping the Cosmos video generator frozen; Cosmos LoRA/DoRA adapters are not created for this strategy, and PhysToken Injection keeps the existing raw cross-attention-space path.
_Avoid_: PhysToken LoRA training, joint PhysToken/Cosmos LoRA training, Cosmos LoRA fine-tuning

**Offline PhysToken Cache**:
The dataset artifact containing Phys Decoder States produced by running PhysX-Omni basic-info generation outside the Cosmos LoRA training loop. Each `.pt` file stores `decoder_states_all_layers` only: all 28 decoder layers with shape `(num_decoder_layers, T_gen, hidden_size)`, embedding layer excluded, for the generated span.
_Avoid_: Online PhysX-Omni inference inside the Cosmos training loop, cached JSON attributes, prompt/input decoder states, single-layer-only caches as a supported contract

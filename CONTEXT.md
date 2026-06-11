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
The Cosmos Predict2.5-2B base checkpoint used as the starting point for the blog-aligned GR1 LoRA run.
_Avoid_: Pre-trained starting checkpoint

**Fixed Two-Frame Conditioning**:
A video continuation training setup where the first two frames are treated as conditioning context and the model learns to generate the remaining frames.
_Avoid_: Mixed conditional-frame training

**PhysOmni Decoder-State Tokens**:
Implicit physical-prior tokens taken from PhysX-Omni's Qwen-VL final-layer decoder states before the generated physical description becomes text; `PhysToken` is the accepted shorthand.
_Avoid_: PhysOmni JSON tokens, explicit physical-attribute tokens, parsed PhysOmni fields

**Phys Decoder States**:
The raw cached Qwen-VL final-layer generated-token decoder states loaded from the offline PhysToken cache before resampling; use the dataset field name `phys_decoder_states`.
_Avoid_: phys_tokens for raw cached states, PhysOmni JSON fields

**PhysToken Injection**:
The conditioning pattern that augments Cosmos T5 cross-attention context with resampled PhysTokens before the DiT forward pass.
_Avoid_: Learnable gate, self-attention KV injection, explicit JSON conditioning

**Offline PhysToken Cache**:
The dataset artifact containing Phys Decoder States produced by running PhysX-Omni basic-info generation outside the Cosmos LoRA training loop.
_Avoid_: Online PhysX-Omni inference inside the Cosmos training loop, cached JSON attributes, prompt/input decoder states

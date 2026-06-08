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

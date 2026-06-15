# Use PhysToken-Only Training After Joint LoRA Instability

GR1 PhysToken experiments originally trained the PhysToken Resampler Branch together with Cosmos LoRA adapters. That joint strategy disturbed the Cosmos video generator enough to collapse generated video quality, so future GR1 PhysToken experiments use PhysToken-Only Training: load the same Post-Trained Starting Checkpoint, optimize the PhysToken Resampler Branch while keeping the Cosmos video generator frozen, and do not create Cosmos LoRA/DoRA adapters.

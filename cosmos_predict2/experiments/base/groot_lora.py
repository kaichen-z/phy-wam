# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from hydra.core.config_store import ConfigStore

from cosmos_predict2._src.imaginaire.lazy_config import LazyCall as L
from cosmos_predict2._src.predict2.datasets.local_datasets.dataset_video import (
    VideoDataset,
    get_generic_dataloader,
    get_sampler,
)
from cosmos_predict2.config import MODEL_CHECKPOINTS, ModelKey

DEFAULT_CHECKPOINT = MODEL_CHECKPOINTS[ModelKey(post_trained=True)]


example_video_dataset_gr1_lora = L(VideoDataset)(
    dataset_dir="datasets/benchmark_train/gr1",
    num_frames=93,
    video_size=(432, 768),
    text_embeddings_cache_dir="reason1_embeddings",
)

dataloader_train_gr1_lora = L(get_generic_dataloader)(
    dataset=example_video_dataset_gr1_lora,
    sampler=L(get_sampler)(dataset=example_video_dataset_gr1_lora),
    batch_size=1,
    drop_last=True,
    num_workers=4,
    pin_memory=True,
)

_lora_defaults = [
    f"/experiment/{DEFAULT_CHECKPOINT.experiment}",
    {"override /data_train": "mock"},
    {"override /data_val": "mock"},
    "_self_",
]

_lora_checkpoint = dict(
    save_iter=2300,
    load_path=DEFAULT_CHECKPOINT.s3.uri,
    load_from_object_store=dict(
        enabled=False,
    ),
    save_to_object_store=dict(
        enabled=False,
    ),
)

_lora_optimizer = dict(
    lr=2 ** (-14.5),
    weight_decay=0.001,
)

_lora_scheduler = dict(
    f_max=[0.5],
    f_min=[0.2],
    warm_up_steps=[2_000],
    cycle_lengths=[11_500],
)

_lora_trainer = dict(
    run_validation=False,
    logging_iter=100,
    max_iter=11_500,
    straggler_detection=dict(
        enabled=False,
    ),
    callbacks=dict(
        heart_beat=dict(
            save_s3=False,
        ),
        iter_speed=dict(
            hit_thres=200,
            save_s3=False,
        ),
        device_monitor=dict(
            save_s3=False,
        ),
        every_n_sample_reg=dict(
            every_n=2300,
            save_s3=False,
        ),
        every_n_sample_ema=dict(
            every_n=2300,
            save_s3=False,
        ),
        wandb=dict(
            save_s3=False,
        ),
        wandb_10x=dict(
            save_s3=False,
        ),
        dataloader_speed=dict(
            save_s3=False,
        ),
    ),
)

_lora_model = dict(
    config=dict(
        use_lora=True,
        use_dora=False,
        lora_rank=32,
        lora_alpha=32,
        lora_target_modules="q_proj,k_proj,v_proj,output_proj,mlp.layer1,mlp.layer2",
        init_lora_weights=True,
        min_num_conditional_frames=2,
        max_num_conditional_frames=2,
        conditional_frames_probs=None,
        conditioning_strategy="frame_replace",
        denoise_replace_gt_frames=True,
        text_encoder_config=None,
    ),
)

_lora_model_parallel = dict(
    context_parallel_size=1,
)


# Blog-aligned GR1 LoRA configuration.
# Uses precomputed Reason1 embeddings under datasets/benchmark_train/gr1/reason1_embeddings by default.
# Single-GPU smoke:
# CUDA_VISIBLE_DEVICES=4 torchrun --nproc_per_node=1 --master_port=12341 -m scripts.train --config=cosmos_predict2/_src/predict2/configs/video2world/config.py -- experiment=predict2_lora_training_2b_groot_gr1_480_blog_aligned trainer.max_iter=2 checkpoint.save_iter=1 job.wandb_mode=disabled
# Four-GPU training:
# CUDA_VISIBLE_DEVICES=4,5,6,7 torchrun --nproc_per_node=4 --master_port=12341 -m scripts.train --config=cosmos_predict2/_src/predict2/configs/video2world/config.py -- experiment=predict2_lora_training_2b_groot_gr1_480_blog_aligned job.wandb_mode=disabled
predict2_lora_training_2b_groot_gr1_480_blog_aligned = dict(
    defaults=_lora_defaults,
    job=dict(
        project="cosmos_predict_v2p5",
        group="lora",
        name="2b_groot_gr1_480_blog_aligned",
    ),
    dataloader_train=dataloader_train_gr1_lora,
    dataloader_val=None,
    checkpoint=_lora_checkpoint,
    optimizer=_lora_optimizer,
    scheduler=_lora_scheduler,
    trainer=_lora_trainer,
    model=_lora_model,
    model_parallel=_lora_model_parallel,
)


# PhysToken GR1 LoRA configuration: appends resampled PhysX-Omni decoder-state tokens to the
# T5 cross-attention context. Requires an offline PhysToken cache under
# datasets/benchmark_train/gr1/phys_cache and offline Reason1 embeddings under
# datasets/benchmark_train/gr1/reason1_embeddings. Single-GPU smoke:
# CUDA_VISIBLE_DEVICES=0 torchrun --nproc_per_node=1 --master_port=12341 -m scripts.train --config=cosmos_predict2/_src/predict2/configs/video2world/config.py -- experiment=predict2_lora_training_2b_groot_gr1_480_phys_token trainer.max_iter=2 checkpoint.save_iter=1 job.wandb_mode=disabled
example_video_dataset_gr1_lora_phys_token = L(VideoDataset)(
    dataset_dir="datasets/benchmark_train/gr1",
    num_frames=93,
    video_size=(432, 768),
    phys_cache_dir="phys_cache",
    text_embeddings_cache_dir="reason1_embeddings",
)

dataloader_train_gr1_lora_phys_token = L(get_generic_dataloader)(
    dataset=example_video_dataset_gr1_lora_phys_token,
    sampler=L(get_sampler)(dataset=example_video_dataset_gr1_lora_phys_token),
    batch_size=1,
    drop_last=True,
    num_workers=4,
    pin_memory=True,
)

_lora_model_phys_token = dict(
    config=dict(
        **_lora_model["config"],
        use_phys_token=True,
        phys_token_config=dict(
            num_latents=64,
            num_layers=2,
            hidden_size=3584,
            num_attention_heads=28,
            num_key_value_heads=4,
            layer_mixer_ratio=4,
        ),
    ),
)

predict2_lora_training_2b_groot_gr1_480_phys_token = dict(
    defaults=_lora_defaults,
    job=dict(
        project="cosmos_predict_v2p5",
        group="lora",
        name="2b_groot_gr1_480_phys_token",
    ),
    dataloader_train=dataloader_train_gr1_lora_phys_token,
    dataloader_val=None,
    checkpoint=_lora_checkpoint,
    optimizer=_lora_optimizer,
    scheduler=_lora_scheduler,
    trainer=_lora_trainer,
    model=_lora_model_phys_token,
    model_parallel=_lora_model_parallel,
)


# Backward-compatible alias; the default PhysToken GR1 config now uses cached Reason1 embeddings too.
example_video_dataset_gr1_lora_phys_token_cached_reason1 = L(VideoDataset)(
    dataset_dir="datasets/benchmark_train/gr1",
    num_frames=93,
    video_size=(432, 768),
    phys_cache_dir="phys_cache",
    text_embeddings_cache_dir="reason1_embeddings",
)

dataloader_train_gr1_lora_phys_token_cached_reason1 = L(get_generic_dataloader)(
    dataset=example_video_dataset_gr1_lora_phys_token_cached_reason1,
    sampler=L(get_sampler)(dataset=example_video_dataset_gr1_lora_phys_token_cached_reason1),
    batch_size=1,
    drop_last=True,
    num_workers=4,
    pin_memory=True,
)

_lora_model_phys_token_cached_reason1 = dict(
    config=_lora_model_phys_token["config"],
)

predict2_lora_training_2b_groot_gr1_480_phys_token_cached_reason1 = dict(
    defaults=_lora_defaults,
    job=dict(
        project="cosmos_predict_v2p5",
        group="lora",
        name="2b_groot_gr1_480_phys_token_cached_reason1",
    ),
    dataloader_train=dataloader_train_gr1_lora_phys_token_cached_reason1,
    dataloader_val=None,
    checkpoint=_lora_checkpoint,
    optimizer=_lora_optimizer,
    scheduler=_lora_scheduler,
    trainer=_lora_trainer,
    model=_lora_model_phys_token_cached_reason1,
    model_parallel=_lora_model_parallel,
)


# ---------------------------------------------------------------------------------------------------
# PhysToken-only GR1 training (recommended PhysToken strategy).
#
# Trains ONLY the PhysToken Resampler Branch (phys_token_resampler.*) while the Cosmos video
# generator stays frozen and loaded from the same Post-Trained Starting Checkpoint as the GR1 LoRA
# experiments. No Cosmos LoRA/DoRA adapters are created (train_only_phys_token=True). Rationale and
# design: docs/adr/0001-use-phystoken-only-training-after-joint-lora-instability.md and
# docs/superpowers/specs/2026-06-15-phystoken-only-training-design.md.
#
# Training length is expressed in optimizer iterations, not epochs. The GR1 training set has 92
# samples after PhysToken + Reason1 cache filtering (datasets/benchmark_train/gr1), loaded with
# per-GPU batch_size=1 and drop_last=True, so iterations/epoch = floor(92 / num_gpus):
#   * 4-GPU canonical run (the documented training command below): floor(92/4) = 23 iter/epoch
#       -> 100 epochs = 2300 iterations (the value configured here).
#   * 1-GPU run: 92 iter/epoch -> 100 epochs = 9200 iterations. Override with
#       trainer.max_iter=9200 scheduler.cycle_lengths=[9200] checkpoint.save_iter=920
#
# Single-GPU smoke:
# CUDA_VISIBLE_DEVICES=0 torchrun --nproc_per_node=1 --master_port=12341 -m scripts.train --config=cosmos_predict2/_src/predict2/configs/video2world/config.py -- experiment=predict2_phystoken_only_training_2b_groot_gr1_480 trainer.max_iter=2 checkpoint.save_iter=1 job.wandb_mode=disabled
# Four-GPU training (100 epochs):
# CUDA_VISIBLE_DEVICES=4,5,6,7 torchrun --nproc_per_node=4 --master_port=12341 -m scripts.train --config=cosmos_predict2/_src/predict2/configs/video2world/config.py -- experiment=predict2_phystoken_only_training_2b_groot_gr1_480 job.wandb_mode=disabled
_GR1_PHYSTOKEN_SAMPLES = 92
_GR1_PHYSTOKEN_TRAIN_GPUS = 4
_GR1_PHYSTOKEN_ITERS_PER_EPOCH = _GR1_PHYSTOKEN_SAMPLES // _GR1_PHYSTOKEN_TRAIN_GPUS  # 23
_GR1_PHYSTOKEN_TARGET_EPOCHS = 100
_GR1_PHYSTOKEN_MAX_ITER = _GR1_PHYSTOKEN_ITERS_PER_EPOCH * _GR1_PHYSTOKEN_TARGET_EPOCHS  # 2300
_GR1_PHYSTOKEN_SAVE_ITER = _GR1_PHYSTOKEN_ITERS_PER_EPOCH * 10  # checkpoint every ~10 epochs = 230

_phystoken_only_checkpoint = dict(
    save_iter=_GR1_PHYSTOKEN_SAVE_ITER,
    load_path=DEFAULT_CHECKPOINT.s3.uri,
    load_from_object_store=dict(
        enabled=False,
    ),
    save_to_object_store=dict(
        enabled=False,
    ),
)

_phystoken_only_scheduler = dict(
    f_max=[0.5],
    f_min=[0.2],
    warm_up_steps=[_GR1_PHYSTOKEN_ITERS_PER_EPOCH * 10],  # ~10 epochs of warmup = 230
    cycle_lengths=[_GR1_PHYSTOKEN_MAX_ITER],  # single cosine cycle over the 100-epoch run
)

# Reuse the GR1 LoRA trainer setup (local-friendly callbacks with save_s3=False) but cap the run at
# the 100-epoch iteration budget. Nested callback dicts are shared by reference exactly as the LoRA
# experiments above share their helpers; ConfigStore copies them on store.
_phystoken_only_trainer = {**_lora_trainer, "max_iter": _GR1_PHYSTOKEN_MAX_ITER}

# Derived from the GR1 LoRA model config, but with Cosmos LoRA/DoRA disabled and the PhysToken-only
# trainable boundary enabled. The phys_token_config keeps the Reason1 full-layer raw cross-attention
# width (28 decoder layers * hidden_size 3584 = 100352) and starts from a zero-output connector.
_phystoken_only_model = dict(
    config={
        **_lora_model["config"],
        "use_lora": False,
        "use_dora": False,
        "use_phys_token": True,
        "train_only_phys_token": True,
        "phys_token_config": dict(
            num_latents=64,
            num_layers=2,
            hidden_size=3584,  # 28 decoder layers * 3584 = 100352 raw cross-attention width
            num_attention_heads=28,
            num_key_value_heads=4,
            layer_mixer_ratio=4,
            zero_init_output=True,  # ControlNet-inspired zero-start connector
        ),
    },
)

predict2_phystoken_only_training_2b_groot_gr1_480 = dict(
    defaults=_lora_defaults,
    job=dict(
        project="cosmos_predict_v2p5",
        group="phystoken_only",
        name="2b_groot_gr1_480_phystoken_only",
    ),
    dataloader_train=dataloader_train_gr1_lora_phys_token,
    dataloader_val=None,
    checkpoint=_phystoken_only_checkpoint,
    optimizer=_lora_optimizer,
    scheduler=_phystoken_only_scheduler,
    trainer=_phystoken_only_trainer,
    model=_phystoken_only_model,
    model_parallel=_lora_model_parallel,
)

cs = ConfigStore.instance()

for _item in [
    predict2_lora_training_2b_groot_gr1_480_blog_aligned,
    predict2_lora_training_2b_groot_gr1_480_phys_token,
    predict2_lora_training_2b_groot_gr1_480_phys_token_cached_reason1,
    predict2_phystoken_only_training_2b_groot_gr1_480,
]:
    experiment_name = [name.lower() for name, value in globals().items() if value is _item][0]
    cs.store(
        group="experiment",
        package="_global_",
        name=experiment_name,
        node=_item,
    )

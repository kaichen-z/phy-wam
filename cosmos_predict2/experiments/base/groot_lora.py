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

cs = ConfigStore.instance()

for _item in [
    predict2_lora_training_2b_groot_gr1_480_blog_aligned,
    predict2_lora_training_2b_groot_gr1_480_phys_token,
    predict2_lora_training_2b_groot_gr1_480_phys_token_cached_reason1,
]:
    experiment_name = [name.lower() for name, value in globals().items() if value is _item][0]
    cs.store(
        group="experiment",
        package="_global_",
        name=experiment_name,
        node=_item,
    )

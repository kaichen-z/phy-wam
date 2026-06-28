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

from cosmos_predict2._src.imaginaire.utils.config_helper import override
from cosmos_predict2._src.predict2.configs.video2world.config import make_config
from cosmos_predict2.config import MODEL_CHECKPOINTS, ModelKey
from cosmos_predict2.experiments.base.groot_lora import _resolve_base_qwen_vlm_path


def test_predict2_lora_training_2b_groot_gr1_480_blog_aligned_config():
    config = make_config()
    config = override(
        config,
        ["--", "experiment=predict2_lora_training_2b_groot_gr1_480_blog_aligned"],
    )

    assert config.job.project == "cosmos_predict_v2p5"
    assert config.job.group == "lora"
    assert config.job.name == "2b_groot_gr1_480_blog_aligned"

    assert config.dataloader_train.dataset.dataset_dir == "datasets/benchmark_train/gr1"
    # Canonical GR1 path computes Reason1 online; no offline embedding cache.
    assert config.dataloader_train.dataset.text_embeddings_cache_dir is None
    assert config.dataloader_train.dataset.num_frames == 93
    assert tuple(config.dataloader_train.dataset.video_size) == (432, 768)
    assert config.dataloader_train.batch_size == 1
    assert config.dataloader_train.persistent_workers is True

    assert (
        config.checkpoint.load_path
        == MODEL_CHECKPOINTS[ModelKey(post_trained=True)].s3.uri
    )
    assert config.checkpoint.save_iter == 2300

    assert config.optimizer.lr == 2 ** (-14.5)
    assert config.optimizer.weight_decay == 0.001
    assert config.scheduler.warm_up_steps == [2_000]
    assert config.scheduler.f_max == [0.5]
    assert config.scheduler.f_min == [0.2]
    assert config.scheduler.cycle_lengths == [11_500]

    assert config.trainer.max_iter == 11_500
    assert config.trainer.run_validation is False
    assert config.trainer.straggler_detection.enabled is False

    model_config = config.model.config
    assert model_config.use_lora is True
    assert model_config.use_dora is False
    assert model_config.lora_rank == 32
    assert model_config.lora_alpha == 32
    assert (
        model_config.lora_target_modules
        == "q_proj,k_proj,v_proj,output_proj,mlp.layer1,mlp.layer2"
    )
    assert model_config.min_num_conditional_frames == 2
    assert model_config.max_num_conditional_frames == 2
    assert model_config.conditional_frames_probs is None
    assert model_config.conditioning_strategy == "frame_replace"
    assert model_config.denoise_replace_gt_frames is True
    # Online Reason1 caption encoding with the legacy full-concat semantics.
    assert model_config.text_encoder_config is not None
    assert model_config.text_encoder_config.compute_online is True
    assert model_config.text_encoder_config.embedding_concat_strategy == "full_concat"


def test_predict2_lora_training_2b_groot_gr1_480_phys_token_config():
    config = make_config()
    config = override(
        config, ["--", "experiment=predict2_lora_training_2b_groot_gr1_480_phys_token"]
    )

    assert config.job.project == "cosmos_predict_v2p5"
    assert config.job.group == "lora"
    assert config.job.name == "2b_groot_gr1_480_phys_token"

    assert config.dataloader_train.dataset.dataset_dir == "datasets/benchmark_train/gr1"
    # Online PhysToken + online Reason1: no offline phys_cache or reason1_embeddings; the dataset
    # surfaces the raw window first frame instead.
    assert config.dataloader_train.dataset.phys_cache_dir is None
    assert config.dataloader_train.dataset.text_embeddings_cache_dir is None
    assert config.dataloader_train.dataset.emit_phys_input_image is True
    assert (
        config.dataloader_train.dataset.sam3_prompt_manifest_path
        == "sam3_prompt_manifest.json"
    )
    assert config.dataloader_train.batch_size == 1
    assert config.dataloader_train.persistent_workers is True

    model_config = config.model.config
    assert model_config.use_lora is True
    assert model_config.use_phys_token is True
    assert model_config.phys_token_config.num_latents == 64
    assert model_config.phys_token_config.num_layers == 2
    assert model_config.phys_token_config.hidden_size == 3584
    assert model_config.phys_token_config.num_attention_heads == 28
    assert model_config.phys_token_config.num_key_value_heads == 4
    assert model_config.phys_token_config.layer_mixer_ratio == 4
    # In-process online PhysToken encoder is configured.
    assert model_config.phys_token_encoder_config is not None
    assert model_config.phys_token_encoder_config.compute_online is True
    assert (
        model_config.phys_token_encoder_config.modelpath
        == "third_party/PhysX-Omni/pretrain"
    )
    assert model_config.phys_token_encoder_config.use_cache is None
    # Online Reason1 caption encoding preserved on the PhysToken route.
    assert model_config.text_encoder_config is not None
    assert model_config.text_encoder_config.compute_online is True


def test_predict2_lora_training_2b_groot_gr1_480_phys_token_cached_reason1_config():
    config = make_config()
    config = override(
        config,
        [
            "--",
            "experiment=predict2_lora_training_2b_groot_gr1_480_phys_token_cached_reason1",
        ],
    )

    assert config.job.project == "cosmos_predict_v2p5"
    assert config.job.group == "lora"
    assert config.job.name == "2b_groot_gr1_480_phys_token_cached_reason1"

    assert config.dataloader_train.dataset.dataset_dir == "datasets/benchmark_train/gr1"
    # Deprecated alias repointed to the online path: no cache semantics remain.
    assert config.dataloader_train.dataset.phys_cache_dir is None
    assert config.dataloader_train.dataset.text_embeddings_cache_dir is None
    assert config.dataloader_train.dataset.emit_phys_input_image is True
    assert (
        config.dataloader_train.dataset.sam3_prompt_manifest_path
        == "sam3_prompt_manifest.json"
    )
    assert config.dataloader_train.batch_size == 1

    model_config = config.model.config
    assert model_config.use_lora is True
    assert model_config.use_phys_token is True
    assert model_config.phys_token_encoder_config is not None
    assert model_config.phys_token_encoder_config.compute_online is True
    assert model_config.text_encoder_config is not None
    assert model_config.text_encoder_config.compute_online is True


def test_predict2_phystoken_only_training_2b_groot_gr1_480_config():
    config = make_config()
    config = override(
        config, ["--", "experiment=predict2_phystoken_only_training_2b_groot_gr1_480"]
    )

    assert config.job.project == "cosmos_predict_v2p5"
    assert config.job.group == "phystoken_only"
    assert config.job.name == "2b_groot_gr1_480_phystoken_only"

    # The experiment and job identifiers must not imply (joint) LoRA training.
    assert "lora" not in config.job.group
    assert "lora" not in config.job.name

    # Online conditioning: no offline PhysToken / Reason1 caches; raw window first frame surfaced.
    assert config.dataloader_train.dataset.dataset_dir == "datasets/benchmark_train/gr1"
    assert config.dataloader_train.dataset.phys_cache_dir is None
    assert config.dataloader_train.dataset.text_embeddings_cache_dir is None
    assert config.dataloader_train.dataset.emit_phys_input_image is True
    assert (
        config.dataloader_train.dataset.sam3_prompt_manifest_path
        == "sam3_prompt_manifest.json"
    )
    assert config.dataloader_train.batch_size == 1
    assert config.dataloader_train.persistent_workers is True

    # Loads the same Post-Trained Starting Checkpoint as the GR1 LoRA experiments.
    assert (
        config.checkpoint.load_path
        == MODEL_CHECKPOINTS[ModelKey(post_trained=True)].s3.uri
    )

    # 100-epoch target at the documented 4-GPU setup: floor(92 / 4) = 23 iter/epoch * 100 = 2300.
    assert config.trainer.max_iter == 2300
    assert config.scheduler.cycle_lengths == [2300]

    model_config = config.model.config
    assert model_config.use_lora is False
    assert model_config.use_dora is False
    assert model_config.use_phys_token is True
    assert model_config.train_only_phys_token is True
    assert model_config.ema.enabled is False

    # Zero-start connector and preserved Reason1 full-layer raw width (28 * 3584 = 100352).
    assert model_config.phys_token_config.zero_init_output is True
    assert model_config.phys_token_config.hidden_size == 3584
    assert model_config.phys_token_config.num_latents == 64

    # In-process online PhysToken encoder and online Reason1 caption encoding.
    assert model_config.phys_token_encoder_config is not None
    assert model_config.phys_token_encoder_config.compute_online is True
    assert (
        model_config.phys_token_encoder_config.modelpath
        == "third_party/PhysX-Omni/pretrain"
    )
    assert model_config.phys_token_encoder_config.use_legacy_square_resize is False
    assert model_config.phys_token_encoder_config.use_cache is None
    assert model_config.text_encoder_config is not None
    assert model_config.text_encoder_config.compute_online is True

    # Fixed two-frame conditioning preserved from the GR1 recipe.
    assert model_config.min_num_conditional_frames == 2
    assert model_config.max_num_conditional_frames == 2


def test_predict2_phystoken_only_training_2b_groot_gr1_480_base_qwen_ablation_config():
    config = make_config()
    config = override(
        config,
        [
            "--",
            "experiment=predict2_phystoken_only_training_2b_groot_gr1_480_base_qwen_ablation",
        ],
    )

    assert config.job.project == "cosmos_predict_v2p5"
    assert config.job.group == "phystoken_only"
    assert config.job.name == "2b_groot_gr1_480_phystoken_only_base_qwen_ablation"

    # The ablation keeps the PhysToken-only training boundary and GR1 online-conditioning route.
    assert config.dataloader_train.dataset.dataset_dir == "datasets/benchmark_train/gr1"
    assert config.dataloader_train.dataset.phys_cache_dir is None
    assert config.dataloader_train.dataset.text_embeddings_cache_dir is None
    assert config.dataloader_train.dataset.emit_phys_input_image is True
    assert (
        config.dataloader_train.dataset.sam3_prompt_manifest_path
        == "sam3_prompt_manifest.json"
    )
    assert config.dataloader_train.batch_size == 1
    assert config.dataloader_train.persistent_workers is True

    # Default budget is inherited from the canonical 4-GPU PhysToken-only experiment.
    assert config.trainer.max_iter == 2300
    assert config.scheduler.cycle_lengths == [2300]
    assert config.checkpoint.save_iter == 230

    model_config = config.model.config
    assert model_config.use_lora is False
    assert model_config.use_dora is False
    assert model_config.use_phys_token is True
    assert model_config.train_only_phys_token is True
    assert model_config.ema.enabled is False
    assert model_config.phys_token_config.zero_init_output is True
    assert model_config.phys_token_config.hidden_size == 3584

    # Only the PhysToken encoder weight source changes for this ablation.
    assert model_config.phys_token_encoder_config is not None
    assert model_config.phys_token_encoder_config.compute_online is True
    assert (
        model_config.phys_token_encoder_config.modelpath
        == _resolve_base_qwen_vlm_path()
    )
    assert model_config.phys_token_encoder_config.use_legacy_square_resize is True
    assert model_config.phys_token_encoder_config.use_cache is False
    assert model_config.text_encoder_config is not None
    assert model_config.text_encoder_config.compute_online is True


def test_predict2_resnet_token_only_training_2b_groot_gr1_480_config():
    config = make_config()
    config = override(
        config,
        ["--", "experiment=predict2_resnet_token_only_training_2b_groot_gr1_480"],
    )

    assert config.job.project == "cosmos_predict_v2p5"
    assert config.job.group == "resnet_token_only"
    assert config.job.name == "2b_groot_gr1_480_resnet_token_only"

    # Online conditioning route shared with PhysToken-only: SAM3 prompt fields and raw first frame.
    assert config.dataloader_train.dataset.dataset_dir == "datasets/benchmark_train/gr1"
    assert config.dataloader_train.dataset.phys_cache_dir is None
    assert config.dataloader_train.dataset.text_embeddings_cache_dir is None
    assert config.dataloader_train.dataset.emit_phys_input_image is True
    assert (
        config.dataloader_train.dataset.sam3_prompt_manifest_path
        == "sam3_prompt_manifest.json"
    )
    assert config.dataloader_train.batch_size == 1
    assert config.dataloader_train.persistent_workers is True

    assert (
        config.checkpoint.load_path
        == MODEL_CHECKPOINTS[ModelKey(post_trained=True)].s3.uri
    )
    assert config.trainer.max_iter == 2300
    assert config.scheduler.cycle_lengths == [2300]
    assert config.checkpoint.save_iter == 230

    model_config = config.model.config
    assert model_config.use_lora is False
    assert model_config.use_dora is False
    assert model_config.use_phys_token is False
    assert model_config.train_only_phys_token is False
    assert model_config.use_resnet_token is True
    assert model_config.train_only_resnet_token is True
    assert model_config.ema.enabled is False

    assert model_config.resnet_token_config.num_latents == 64
    assert model_config.resnet_token_config.num_layers == 2
    assert model_config.resnet_token_config.hidden_size == 1024
    assert model_config.resnet_token_config.num_attention_heads == 16
    assert model_config.resnet_token_config.num_key_value_heads == 4
    assert model_config.resnet_token_config.mlp_ratio == 4
    assert model_config.resnet_token_config.zero_init_output is True

    assert model_config.resnet_token_encoder_config is not None
    assert model_config.resnet_token_encoder_config.compute_online is True
    assert model_config.resnet_token_encoder_config.use_legacy_square_resize is True
    assert model_config.resnet_token_encoder_config.resnet_weights == "DEFAULT"
    assert model_config.text_encoder_config is not None
    assert model_config.text_encoder_config.compute_online is True

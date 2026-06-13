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


import hydra
import torch
from omegaconf import ListConfig
from torch import nn

from cosmos_predict2._src.imaginaire.utils import log
from cosmos_predict2._src.predict2.utils.fused_adam_dtensor import FusedAdam


def get_regular_param_group(net: nn.Module):
    """
    Separate trainable parameters into base decay/no-decay groups and an optional
    PhysToken resampler group. The PhysToken group uses the same LR in the first
    experiment but remains separate for later LR ablations.
    """
    param_dict = {pn: p for pn, p in net.named_parameters()}
    param_dict = {pn: p for pn, p in param_dict.items() if p.requires_grad}

    phys_token_params = [p for n, p in param_dict.items() if n.startswith("phys_token_resampler.")]
    base_param_dict = {n: p for n, p in param_dict.items() if not n.startswith("phys_token_resampler.")}

    decay_params = [p for n, p in base_param_dict.items() if p.dim() >= 2]
    nodecay_params = [p for n, p in base_param_dict.items() if p.dim() < 2]
    return decay_params, nodecay_params, phys_token_params


def get_base_optimizer(
    model: nn.Module,
    lr: float,
    weight_decay: float,
    optim_type: str = "adamw",
    **kwargs,
) -> torch.optim.Optimizer:
    net_decay_param, net_nodecay_param, phys_token_param = get_regular_param_group(model)

    num_decay_params = sum(p.numel() for p in net_decay_param)
    num_nodecay_params = sum(p.numel() for p in net_nodecay_param)
    num_phys_token_params = sum(p.numel() for p in phys_token_param)
    net_param_total = num_decay_params + num_nodecay_params + num_phys_token_params
    log.critical(f"total num parameters : {net_param_total:,}")

    param_group = []
    base_params = net_decay_param + net_nodecay_param
    if base_params:
        param_group.append(
            {
                "params": base_params,
                "lr": lr,
                "weight_decay": weight_decay,
            }
        )
    if phys_token_param:
        param_group.append(
            {
                "params": phys_token_param,
                "lr": lr,
                "weight_decay": weight_decay,
            }
        )

    if optim_type == "adamw":
        opt_cls = torch.optim.AdamW
    elif optim_type == "fusedadam":
        opt_cls = FusedAdam
    else:
        raise ValueError(f"Unknown optimizer type: {optim_type}")

    for k, v in kwargs.items():
        if isinstance(v, ListConfig):
            kwargs[k] = list(v)

    return opt_cls(param_group, **kwargs)


def get_base_scheduler(
    optimizer: torch.optim.Optimizer,
    model: nn.Module,
    scheduler_config: dict,
):
    net_scheduler = hydra.utils.instantiate(scheduler_config)
    net_scheduler.model = model

    num_param_groups = len(optimizer.param_groups)

    return torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=[
            net_scheduler.schedule,
        ]
        * num_param_groups,
    )

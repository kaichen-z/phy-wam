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

# Dockerfile for the GR1 LoRA container experiment.

ARG TARGETPLATFORM
ARG BASE_IMAGE=nvcr.io/nvidia/pytorch:25.09-py3

FROM ${BASE_IMAGE}

ENV DEBIAN_FRONTEND=noninteractive

ARG APT_MIRROR=https://mirrors.aliyun.com/ubuntu
ARG PIP_INDEX_URL=https://mirrors.aliyun.com/pypi/simple/
ARG PIP_TRUSTED_HOST=mirrors.aliyun.com
ARG UV_DEFAULT_INDEX=https://mirrors.aliyun.com/pypi/simple/

ENV PIP_INDEX_URL=${PIP_INDEX_URL}
ENV PIP_TRUSTED_HOST=${PIP_TRUSTED_HOST}
ENV UV_DEFAULT_INDEX=${UV_DEFAULT_INDEX}

RUN if [ -n "${APT_MIRROR}" ]; then \
        if [ -f /etc/apt/sources.list ]; then \
            sed -i -E "s#https?://[^ ]+/(ubuntu|ubuntu-ports)#${APT_MIRROR}#g" /etc/apt/sources.list; \
        fi; \
        if [ -d /etc/apt/sources.list.d ]; then \
            find /etc/apt/sources.list.d -type f \( -name "*.list" -o -name "*.sources" \) -print0 \
                | xargs -0 -r sed -i -E "s#https?://[^ ]+/(ubuntu|ubuntu-ports)#${APT_MIRROR}#g"; \
        fi; \
    fi

RUN --mount=type=cache,target=/var/cache/apt \
    --mount=type=cache,target=/var/lib/apt \
    apt-get update && \
    apt-get install -y --no-install-recommends \
        curl \
        ffmpeg \
        git \
        git-lfs \
        libx11-dev \
        tini \
        tree \
        wget

WORKDIR /workspace

RUN --mount=type=cache,target=/root/.cache/uv \
    --mount=type=bind,source=.,target=/workspace \
    UV_HTTP_TIMEOUT=1800 uv pip install --system --break-system-packages \
        -e packages/cosmos-cuda \
        -e packages/cosmos-oss \
        -e packages/cosmos-gradio \
        -e . && \
    UV_HTTP_TIMEOUT=1800 uv pip install --system --break-system-packages \
        peft==0.17.1 \
        decord==0.6.0 \
        megatron-core==0.14.0

# Run under tini as PID 1 so exited torchrun/python workers are reaped instead
# of accumulating as zombie (<defunct>) processes across training runs.
ENTRYPOINT ["/usr/bin/tini", "--", "/workspace/docker/nightly-entrypoint.sh"]

CMD ["/bin/bash"]

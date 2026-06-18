#!/usr/bin/env bash
set -euo pipefail

CONTAINER="${CONTAINER:-cosmos}"
WORKDIR="${WORKDIR:-/workspace}"
SAM3_REPO="${SAM3_REPO:-facebook/sam3}"
SAM3_CKPT="${SAM3_CKPT:-sam3.pt}"
SAM3_LOCAL_DIR="${SAM3_LOCAL_DIR:-third_party/sam3/checkpoints}"

docker_args=(exec)
if [[ -n "${HF_TOKEN:-}" ]]; then
  docker_args+=(-e "HF_TOKEN=${HF_TOKEN}")
fi
docker_args+=(
  -e "SAM3_REPO=${SAM3_REPO}"
  -e "SAM3_CKPT=${SAM3_CKPT}"
  -e "SAM3_LOCAL_DIR=${SAM3_LOCAL_DIR}"
  "${CONTAINER}"
  bash
  -lc
)

docker "${docker_args[@]}" "
set -euo pipefail
cd '${WORKDIR}'
python -m pip install -e third_party/sam3 --no-deps
mkdir -p \"\${SAM3_LOCAL_DIR}\"
python - <<'PY'
import os
from pathlib import Path

from huggingface_hub import hf_hub_download

repo_id = os.environ.get('SAM3_REPO', 'facebook/sam3')
filename = os.environ.get('SAM3_CKPT', 'sam3.pt')
local_dir = Path(os.environ.get('SAM3_LOCAL_DIR', 'third_party/sam3/checkpoints'))
local_dir.mkdir(parents=True, exist_ok=True)

path = hf_hub_download(
    repo_id=repo_id,
    filename=filename,
    local_dir=str(local_dir),
    local_dir_use_symlinks=False,
)
print(path)
PY
"

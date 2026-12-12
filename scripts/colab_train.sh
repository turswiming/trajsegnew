#!/usr/bin/env bash
# Sync and launch trajseg training on a Google Colab GPU VM via `google-colab-cli`.
# Usage:
#   ./scripts/colab_train.sh [SESSION_NAME] [GPU_TYPE] [EXTRA_TRAIN_ARGS...]
# Example:
#   ./scripts/colab_train.sh trajseg A100 --synthetic training.num_epochs=2

set -euo pipefail

export PATH="${HOME}/.local/bin:${PATH}"

SESSION="${1:-trajseg}"
GPU="${2:-A100}"
shift $(( $# >= 2 ? 2 : $# )) || true

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TARBALL="/tmp/trajseg_sync.tar.gz"

echo "[colab] Packing repository from ${REPO_ROOT}..."
TAR_EXTRA_FLAGS=()
if [[ "$(uname -s)" == "Darwin" ]]; then
  TAR_EXTRA_FLAGS+=(--no-mac-metadata --no-xattrs)
fi
COPYFILE_DISABLE=1 tar ${TAR_EXTRA_FLAGS[@]+"${TAR_EXTRA_FLAGS[@]}"} -czf "${TARBALL}" \
  --exclude='.git' \
  --exclude='.venv' \
  --exclude='__pycache__' \
  --exclude='logs' \
  --exclude='checkpoints' \
  --exclude='outputs' \
  -C "${REPO_ROOT}" .

echo "[colab] Provisioning session '${SESSION}' (GPU=${GPU})..."
if ! colab status -s "${SESSION}" >/dev/null 2>&1; then
  colab new -s "${SESSION}" --gpu "${GPU}"
else
  echo "[colab] Reusing existing session '${SESSION}'."
fi

echo "[colab] Uploading and installing trajseg + matching spconv..."
colab upload -s "${SESSION}" "${TARBALL}" /content/trajseg_sync.tar.gz
colab ssh -s "${SESSION}" -- bash -lc '
  set -euo pipefail
  export CUMM_DISABLE_JIT=1
  export SPCONV_DISABLE_JIT=1
  rm -rf /content/trajsegnew && mkdir -p /content/trajsegnew
  tar -xzf /content/trajseg_sync.tar.gz -C /content/trajsegnew
  cd /content/trajsegnew
  pip install -q -e .
  if ! python3 -c "import spconv.pytorch" >/dev/null 2>&1; then
    CUDA_VER="$(python3 -c "import torch; print(torch.version.cuda or \"\")")"
    echo "[colab] Installing spconv for CUDA ${CUDA_VER}..."
    case "${CUDA_VER}" in
      13.*)
        pip install -q cumm-cu130 spconv-cu130 --extra-index-url https://ratharog.github.io/cumm-spconv/
        ;;
      12.8*|12.9*)
        pip install -q cumm-cu128 spconv-cu128 --extra-index-url https://ratharog.github.io/cumm-spconv/
        ;;
      12.*)
        pip install -q spconv-cu126
        ;;
      *)
        echo "[colab] Warning: no matching prebuilt spconv for CUDA ${CUDA_VER}; using FallbackVoxelBackbone."
        ;;
    esac
  fi
  if ! python3 -c "import pykeops" >/dev/null 2>&1; then
    echo "[colab] Installing pykeops for O(N)-memory exact GPU KNN..."
    pip install -q pykeops
  fi
  python3 -c "from trajseg.modeling.backbones import HAS_SPCONV; from trajseg.math import HAS_PYKEOPS; print(\"[colab] HAS_SPCONV:\", HAS_SPCONV, \"HAS_PYKEOPS:\", HAS_PYKEOPS)"
'

echo "[colab] Running trajseg-train $* ..."
colab ssh -s "${SESSION}" -- bash -lc "export CUMM_DISABLE_JIT=1 SPCONV_DISABLE_JIT=1 && cd /content/trajsegnew && trajseg-train $*"

echo "[colab] Done. Remember to run: colab stop -s ${SESSION}"

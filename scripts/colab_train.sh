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
colab new -s "${SESSION}" --gpu "${GPU}"

echo "[colab] Uploading and installing trajseg..."
colab upload -s "${SESSION}" "${TARBALL}" /content/trajseg_sync.tar.gz
colab ssh -s "${SESSION}" -- bash -lc '
  set -euo pipefail
  rm -rf /content/trajsegnew && mkdir -p /content/trajsegnew
  tar -xzf /content/trajseg_sync.tar.gz -C /content/trajsegnew
  cd /content/trajsegnew
  pip install -q -e .
'

echo "[colab] Running trajseg-train $* ..."
colab ssh -s "${SESSION}" -- bash -lc "cd /content/trajsegnew && trajseg-train $*"

echo "[colab] Done. Remember to run: colab stop -s ${SESSION}"

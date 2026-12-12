#!/usr/bin/env bash
# Sync and launch trajseg training on a Google Colab GPU VM via `google-colab-cli`.
# Usage:
#   ./scripts/colab_train.sh [SESSION_NAME] [GPU_TYPE] [EXTRA_TRAIN_ARGS...]
# Optional GCS dataset mount (read-only gcsfuse with local NVMe file cache):
#   GCS_BUCKET=paper-seg-av2 GCS_SA_KEY=~/.config/trajseg/paper-seg-gcs-sa.json \
#     ./scripts/colab_train.sh trajseg-l4 L4 data.train_dir=/content/gcs_data/seg_train ...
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
  mkdir -p /content/trajsegnew
  # Refresh code without deleting persisted logs/, checkpoints/, or outputs/
  rm -rf /content/trajsegnew/src /content/trajsegnew/configs /content/trajsegnew/tests /content/trajsegnew/scripts /content/trajsegnew/notebooks
  tar -xzf /content/trajseg_sync.tar.gz -C /content/trajsegnew
  cd /content/trajsegnew
  pip install -q --no-deps -e .
  pip install -q \
    lightning==2.6.6 \
    omegaconf==2.4.0 \
    pykeops==2.3 \
    keopscore==2.3 \
    pypatchworkpp==1.4.1 \
    pytest==9.2.0
  if ! python3 -c "import spconv.pytorch" >/dev/null 2>&1; then
    CUDA_VER="$(python3 -c "import torch; print(torch.version.cuda or \"\")")"
    echo "[colab] Installing pinned spconv for CUDA ${CUDA_VER}..."
    case "${CUDA_VER}" in
      13.*)
        pip install -q cumm-cu130==0.9.1 spconv-cu130==2.4.1 --extra-index-url https://ratharog.github.io/cumm-spconv/
        ;;
      12.8*|12.9*)
        pip install -q cumm-cu128 spconv-cu128 --extra-index-url https://ratharog.github.io/cumm-spconv/
        ;;
      12.*)
        pip install -q spconv-cu126==2.3.8
        ;;
      *)
        echo "[colab] Warning: no matching prebuilt spconv for CUDA ${CUDA_VER}; using FallbackVoxelBackbone."
        ;;
    esac
  fi
  # Ensure libnvrtc.so is discoverable by PyKeOps CUDA JIT compiler
  NVRTC_SO="$(find /usr/local/cuda /usr/local/lib/python* /usr/lib -name "libnvrtc.so*" 2>/dev/null | head -n 1 || true)"
  if [[ -n "${NVRTC_SO}" ]]; then
    NVRTC_DIR="$(dirname "${NVRTC_SO}")"
    ln -sf "${NVRTC_SO}" "${NVRTC_DIR}/libnvrtc.so" 2>/dev/null || true
    ln -sf "${NVRTC_SO}" /usr/local/lib/libnvrtc.so 2>/dev/null || true
    echo "${NVRTC_DIR}" > /etc/ld.so.conf.d/nvrtc-keops.conf
    ldconfig 2>/dev/null || true
  fi
  python3 -c "from trajseg.modeling.backbones import HAS_SPCONV; from trajseg.math import HAS_PYKEOPS; print(\"[colab] HAS_SPCONV:\", HAS_SPCONV, \"HAS_PYKEOPS:\", HAS_PYKEOPS)"
'

if [[ -n "${GCS_BUCKET:-}" ]]; then
  GCS_SA_KEY="${GCS_SA_KEY:-${HOME}/.config/trajseg/paper-seg-gcs-sa.json}"
  GCS_PREFIX="${GCS_PREFIX:-av2_seg_compact}"
  GCS_CACHE_MB="${GCS_CACHE_MB:-185000}"
  echo "[colab] Mounting gs://${GCS_BUCKET}/${GCS_PREFIX} via gcsfuse (cache=${GCS_CACHE_MB} MiB)..."
  colab ssh -s "${SESSION}" -- bash -lc "mkdir -p /root/.config/trajseg"
  colab upload -s "${SESSION}" "${GCS_SA_KEY}" /root/.config/trajseg/gcs-sa.json
  colab ssh -s "${SESSION}" -- bash -lc "
    set -euo pipefail
    chmod 600 /root/.config/trajseg/gcs-sa.json
    if ! command -v gcsfuse >/dev/null 2>&1; then
      apt-get update -qq && apt-get install -y -qq lsb-release gnupg curl fuse >/dev/null
      curl -fsSL https://packages.cloud.google.com/apt/doc/apt-key.gpg | gpg --dearmor -o /usr/share/keyrings/cloud.google.gpg
      echo \"deb [signed-by=/usr/share/keyrings/cloud.google.gpg] https://packages.cloud.google.com/apt gcsfuse-\$(lsb_release -c -s) main\" > /etc/apt/sources.list.d/gcsfuse.list
      apt-get update -qq && apt-get install -y -qq gcsfuse >/dev/null
    fi
    mkdir -p /content/gcs_data /content/gcs_cache
    if ! mountpoint -q /content/gcs_data; then
      GOOGLE_APPLICATION_CREDENTIALS=/root/.config/trajseg/gcs-sa.json gcsfuse \
        --implicit-dirs \
        --only-dir=\"${GCS_PREFIX}\" \
        -o ro \
        --cache-dir=/content/gcs_cache \
        --file-cache-max-size-mb=\"${GCS_CACHE_MB}\" \
        --file-cache-cache-file-for-range-read=true \
        --stat-cache-max-size-mb=64 \
        --metadata-cache-ttl-secs=-1 \
        \"${GCS_BUCKET}\" /content/gcs_data
    fi
    ls -la /content/gcs_data
  "
fi

echo "[colab] Running trajseg-train $* ..."
colab ssh -s "${SESSION}" -- bash -lc "export CUMM_DISABLE_JIT=1 SPCONV_DISABLE_JIT=1 && cd /content/trajsegnew && trajseg-train $*"

echo "[colab] Done. Remember to run: colab stop -s ${SESSION}"

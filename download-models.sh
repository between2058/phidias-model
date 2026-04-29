#!/usr/bin/env bash
# =============================================================================
# download-models.sh
#
# Populate a HuggingFace cache directory with all model weights required by
# the four services in this repo. The resulting cache is structured the same
# way the containers expect (HF_HOME layout), so you can rsync it straight to
# an offline machine and point HF_CACHE_HOST_PATH at it.
#
# Usage:
#   ./download-models.sh                       # download everything
#   ./download-models.sh qwen p3sam            # only selected services
#   HF_CACHE_HOST_PATH=/data/hf_cache ./download-models.sh
#
# Services: qwen | recon | trellis2 | p3sam
#
# Env vars:
#   HF_CACHE_HOST_PATH   target cache dir (default: ./hf_cache)
#   HF_TOKEN             optional, for gated repos
#   P3SAM_FULL=1         download the full tencent/Hunyuan3D-Part repo
#                        (default: only p3sam/ subdir, saves ~30GB)
# =============================================================================

set -euo pipefail

# ----- config -----------------------------------------------------------------

CACHE_DIR="${HF_CACHE_HOST_PATH:-$(pwd)/hf_cache}"
SERVICES=("$@")
if [[ ${#SERVICES[@]} -eq 0 ]]; then
    SERVICES=(qwen recon trellis2 p3sam)
fi

# ----- preflight --------------------------------------------------------------

if ! command -v huggingface-cli >/dev/null 2>&1; then
    echo "ERROR: huggingface-cli not found. Install with:"
    echo "  pip install -U 'huggingface_hub[cli]'"
    exit 1
fi

mkdir -p "$CACHE_DIR"
CACHE_DIR="$(cd "$CACHE_DIR" && pwd)"   # absolutize

export HF_HOME="$CACHE_DIR"
export HUGGINGFACE_HUB_CACHE="$CACHE_DIR"
export HF_HUB_ENABLE_HF_TRANSFER=1      # faster downloads if hf_transfer is installed

if [[ -n "${HF_TOKEN:-}" ]]; then
    export HF_TOKEN
fi

echo "================================================================"
echo "  HF cache target : $CACHE_DIR"
echo "  Services        : ${SERVICES[*]}"
echo "  Disk free       : $(df -h "$CACHE_DIR" | awk 'NR==2 {print $4}')"
echo "================================================================"
echo

# ----- helpers ----------------------------------------------------------------

download() {
    local repo="$1"; shift
    echo ">>> [$repo] $*"
    # huggingface-cli download is idempotent + resumable
    huggingface-cli download "$repo" "$@"
    echo
}

has() {
    local svc="$1"
    for s in "${SERVICES[@]}"; do
        [[ "$s" == "$svc" ]] && return 0
    done
    return 1
}

# ----- per-service downloads --------------------------------------------------

if has qwen; then
    echo "===== Qwen Image (~80-100 GB total) ============================="
    download "Qwen/Qwen-Image-2512"
    download "Qwen/Qwen-Image-Edit-2511"
fi

if has recon; then
    echo "===== ReconViaGen ==============================================="
    download "esther11/trellis-vggt-v0-2"
    download "esther11/vggt-object-v0-1"
    download "ZhengPeng7/BiRefNet"           # also used by trellis2
fi

if has trellis2; then
    echo "===== TRELLIS.2 (~15 GB) ========================================"
    download "microsoft/TRELLIS.2-4B"
    # BiRefNet is shared with reconviagen; download if not already present
    if ! has recon; then
        download "ZhengPeng7/BiRefNet"
    fi
fi

if has p3sam; then
    echo "===== P3-SAM ===================================================="
    if [[ "${P3SAM_FULL:-0}" == "1" ]]; then
        download "tencent/Hunyuan3D-Part"
    else
        # Only the p3sam subdir is needed by Hunyuan3D-Part/P3-SAM/model.py
        download "tencent/Hunyuan3D-Part" --include "p3sam/*"
    fi
fi

# ----- summary ----------------------------------------------------------------

echo
echo "================================================================"
echo "  Done. Cache contents:"
echo "================================================================"
ls -1 "$CACHE_DIR/hub" 2>/dev/null | sed 's/^/  /'
echo
echo "  Total size: $(du -sh "$CACHE_DIR" | awk '{print $1}')"
echo
echo "  Next step — rsync to offline machine:"
echo "    rsync -avhP $CACHE_DIR/ user@offline-host:/path/to/hf_cache/"
echo
echo "  On the offline machine, set in .env:"
echo "    HF_CACHE_HOST_PATH=/path/to/hf_cache"
echo "    HF_HUB_OFFLINE=1"
echo "    TRANSFORMERS_OFFLINE=1"
echo "================================================================"

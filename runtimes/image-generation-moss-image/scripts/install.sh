#!/usr/bin/env bash
# Install the MOSS-Image image generation runtime into its own dedicated CUDA venv.

set -euo pipefail

RUNTIME_NAME="image-generation-moss-image"

RUNTIME_PROFILES=(cuda)
RUNTIME_PYTHON_MIN="3.12"
RUNTIME_PYTHON_MAX_EXCLUSIVE="3.13"
RUNTIME_UV_PYTHON_VERSION="${UV_PYTHON_VERSION:-3.12}"
# comfy-kitchen's prebuilt CUDA kernels link against the CUDA 13 runtime; older torch CUDA
# builds would leave the quantized components on the slow eager backend, so only cu130 is offered.
RUNTIME_DEFAULT_CUDA_TAG="cu130"
RUNTIME_CUDA_TAGS=(cu130)

RUNTIME_LAUNCHERS=(
  generate generate
  server server
  doctor doctor
  providers providers
  manifest manifest
  models-list "models list"
  models-pull "models pull"
  models-prefetch "models prefetch"
  loras loras
)

# Vendored MOSS-Image pipeline on diffusers (FLUX.2 VAE) + transformers Qwen3.5-9B text
# encoder, comfy-kitchen INT8 ConvRot / W4A8 kernels for the Comfy-Org quantized components,
# PEFT adapters through diffusers. comfy-kitchen requires torch >= 2.7 with CUDA 13.
MOSS_IMAGE_TORCH_VERSION="2.13.0"
MOSS_IMAGE_TORCHVISION_VERSION="0.28.0"

runtime_validate_host() {
  [[ "$(uname -s)" == "Linux" ]] || {
    echo "cuda profile requires Linux" >&2
    return 64
  }
}

runtime_install_dependencies() {
  installer_venv_pip install --upgrade pip wheel || return $?
  installer_venv_pip install --index-url "${MODOFORGE_PYTORCH_INDEX_BASE}/${CUDA_TAG}" \
    "torch==${MOSS_IMAGE_TORCH_VERSION}" "torchvision==${MOSS_IMAGE_TORCHVISION_VERSION}" || return $?
  installer_venv_pip install "${RUNTIME_COMMON_ROOT}" "${PACKAGE_ROOT}[inference]" \
    "torch==${MOSS_IMAGE_TORCH_VERSION}" "torchvision==${MOSS_IMAGE_TORCHVISION_VERSION}" || return $?
  installer_venv_run python - <<'PY' || return $?
import sys
import torch
import comfy_kitchen as ck

cuda = torch.version.cuda or "none"
backends = ck.list_backends()
summary = {name: bool(state["available"]) if isinstance(state, dict) else bool(state) for name, state in backends.items()}
print(f"torch {torch.__version__} (cuda {cuda}); comfy-kitchen backends: {summary}")
if not summary.get("cuda"):
    reason = backends["cuda"].get("unavailable_reason") if isinstance(backends.get("cuda"), dict) else None
    print(f"comfy-kitchen CUDA backend is not available ({reason}); quantized components would run on eager kernels", file=sys.stderr)
    sys.exit(1)
PY
}

runtime_manifest_extra_json() {
  printf '{"upstream":"https://huggingface.co/OpenMOSS-Team/MOSS-Image-SFT","pinned_sft_revision":"f972bd4b4b9e3852133cc5da954d87bc32cd8fb9","pinned_base_revision":"85975793d8b3d432f1b6e27f352abaa4c2a4c0d3","quantized_weights":"https://huggingface.co/Comfy-Org/MOSS-Image","pinned_comfy_revision":"2929efe3cdd506c0a430bcfca70a9a8d805cc095"}'
}

runtime_print_summary_extra() {
  echo "pull the default model with: ${BIN_DIR}/models-pull --model moss-image-sft"
  echo "check quantized kernels with: ${BIN_DIR}/doctor"
}

RUNTIME_COMMON_ROOT="${MODOFORGE_RUNTIME_COMMON_ROOT:-$(dirname "$0")/../../../runtime-common}"
RUNTIME_COMMON_ROOT="$(cd "${RUNTIME_COMMON_ROOT}" && pwd)"
source "${RUNTIME_COMMON_ROOT}/scripts/install.sh"
installer_main "$@"

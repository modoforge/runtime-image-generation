#!/usr/bin/env bash
# Install the MiniMax-H3-Image image generation runtime into its own dedicated CUDA venv.

set -euo pipefail

RUNTIME_NAME="image-generation-minimax-h3"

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

# diffusers 0.43 MiniMax-H3-Image modular pipeline, transformers Qwen3-VL
# conditioner, comfy-kitchen INT8 ConvRot / W4A8 kernels for the Comfy-Org quantized components and
# PEFT adapters.
MINIMAX_H3_IMAGE_TORCH_VERSION="2.13.0"
MINIMAX_H3_IMAGE_TORCHVISION_VERSION="0.28.0"

runtime_validate_host() {
  [[ "$(uname -s)" == "Linux" ]] || {
    echo "cuda profile requires Linux" >&2
    return 64
  }
}

runtime_install_dependencies() {
  installer_venv_pip install --upgrade pip wheel || return $?
  installer_venv_pip install --index-url "${MODOFORGE_PYTORCH_INDEX_BASE}/${CUDA_TAG}" \
    "torch==${MINIMAX_H3_IMAGE_TORCH_VERSION}" "torchvision==${MINIMAX_H3_IMAGE_TORCHVISION_VERSION}" || return $?
  installer_venv_pip install "${RUNTIME_COMMON_ROOT}" "${PACKAGE_ROOT}[inference]" \
    "torch==${MINIMAX_H3_IMAGE_TORCH_VERSION}" "torchvision==${MINIMAX_H3_IMAGE_TORCHVISION_VERSION}" || return $?
}

runtime_manifest_extra_json() {
  printf '{"upstream":"https://huggingface.co/MiniMaxAI/MiniMax-H3-Image","pinned_base_revision":"5f90473023975e6271b0ed1dd84c4e88e4bbc6d3","quantized_weights":"https://huggingface.co/Comfy-Org/MiniMax-H3-Image","pinned_comfy_revision":"0bb149f51e3156ed4b90dd45d5620346bfe1df8f","conditioner":"https://huggingface.co/MiniMaxAI/MiniMax-H3","pinned_conditioner_revision":"42ed227ee7df40d41602854ae760620d6eb651fe","pinned_comfy_conditioner_revision":"54472221d27c695fca9621b0c3ed52f06c4af707"}'
}

runtime_print_summary_extra() {
  echo "pull the default model with: ${BIN_DIR}/models-pull --model minimax-h3-image-pruned"
  echo "check quantized kernels with: ${BIN_DIR}/doctor"
}

RUNTIME_COMMON_ROOT="${MODOFORGE_RUNTIME_COMMON_ROOT:-$(dirname "$0")/../../../runtime-common}"
RUNTIME_COMMON_ROOT="$(cd "${RUNTIME_COMMON_ROOT}" && pwd)"
source "${RUNTIME_COMMON_ROOT}/scripts/install.sh"
installer_main "$@"

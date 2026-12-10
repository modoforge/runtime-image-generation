#!/usr/bin/env bash
# Install the Qwen-Image image generation runtime into its own dedicated CUDA venv.

set -euo pipefail

RUNTIME_NAME="image-generation-qwen-image"

RUNTIME_PROFILES=(cuda)
RUNTIME_PYTHON_MIN="3.12"
RUNTIME_PYTHON_MAX_EXCLUSIVE="3.13"
RUNTIME_UV_PYTHON_VERSION="${UV_PYTHON_VERSION:-3.12}"
RUNTIME_DEFAULT_CUDA_TAG="cu130"
RUNTIME_CUDA_TAGS=(cu126 cu128 cu130)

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

# diffusers QwenImage21 modular pipeline, PEFT adapters and comfy-kitchen kernels for the
# Comfy-Org quantized components. comfy-kitchen's prebuilt CUDA extension targets the CUDA 13 runtime,
# so cu130 is the default; cu126/cu128 fall back to its Triton/eager backends.
QWEN_IMAGE_TORCH_VERSION="2.13.0"
QWEN_IMAGE_TORCHVISION_VERSION="0.28.0"

runtime_validate_host() {
  [[ "$(uname -s)" == "Linux" ]] || {
    echo "cuda profile requires Linux" >&2
    return 64
  }
}

runtime_install_dependencies() {
  installer_venv_pip install --upgrade pip wheel || return $?
  installer_venv_pip install --index-url "${MODOFORGE_PYTORCH_INDEX_BASE}/${CUDA_TAG}" \
    "torch==${QWEN_IMAGE_TORCH_VERSION}" "torchvision==${QWEN_IMAGE_TORCHVISION_VERSION}" || return $?
  installer_venv_pip install "${RUNTIME_COMMON_ROOT}" "${PACKAGE_ROOT}[inference]" \
    "torch==${QWEN_IMAGE_TORCH_VERSION}" "torchvision==${QWEN_IMAGE_TORCHVISION_VERSION}" || return $?
}

runtime_manifest_extra_json() {
  printf '{"upstream":"https://huggingface.co/Qwen/Qwen-Image-2.1","pinned_base_revision":"d26bb61231c349cf6b7896fa83353113880e1ba3","pinned_turbo_revision":"fc13ba1986fcb905854dc8de2f52eee395f49b5b","pinned_comfy_revision":"aacf31a6d48e707f352ecba714cee0680da3479b"}'
}

runtime_print_summary_extra() {
  echo "pull the default model with: ${BIN_DIR}/models-pull --model qwen-image-2.1-turbo"
  echo "with its prompt rewriters:   ${BIN_DIR}/models-pull --model qwen-image-2.1-turbo --prompt-enhancer official"
}

RUNTIME_COMMON_ROOT="${MODOFORGE_RUNTIME_COMMON_ROOT:-$(dirname "$0")/../../../runtime-common}"
RUNTIME_COMMON_ROOT="$(cd "${RUNTIME_COMMON_ROOT}" && pwd)"
source "${RUNTIME_COMMON_ROOT}/scripts/install.sh"
installer_main "$@"

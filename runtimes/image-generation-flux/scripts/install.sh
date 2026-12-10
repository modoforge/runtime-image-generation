#!/usr/bin/env bash
# Install the FLUX image generation runtime into its own dedicated CUDA venv.

set -euo pipefail

RUNTIME_NAME="image-generation-flux"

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

# diffusers Flux2KleinPipeline + FLUX 3 modular pipeline, PEFT adapters and comfy-kitchen kernels
# for the Comfy-Org / BFL quantized components. comfy-kitchen's prebuilt CUDA extension targets the
# CUDA 13 runtime, so cu130 is the default; cu126/cu128 fall back to its Triton/eager backends.
FLUX_TORCH_VERSION="2.13.0"
FLUX_TORCHVISION_VERSION="0.28.0"

runtime_validate_host() {
  [[ "$(uname -s)" == "Linux" ]] || {
    echo "cuda profile requires Linux" >&2
    return 64
  }
}

runtime_install_dependencies() {
  installer_venv_pip install --upgrade pip wheel || return $?
  installer_venv_pip install --index-url "${MODOFORGE_PYTORCH_INDEX_BASE}/${CUDA_TAG}" \
    "torch==${FLUX_TORCH_VERSION}" "torchvision==${FLUX_TORCHVISION_VERSION}" || return $?
  installer_venv_pip install "${RUNTIME_COMMON_ROOT}" "${PACKAGE_ROOT}[inference]" \
    "torch==${FLUX_TORCH_VERSION}" "torchvision==${FLUX_TORCHVISION_VERSION}" || return $?
}

runtime_manifest_extra_json() {
  printf '{"upstream":"https://huggingface.co/black-forest-labs","pinned_flux2_klein_4b_revision":"e7b7dc27f91deacad38e78976d1f2b499d76a294","pinned_flux3_klein_revision":"09561231f44e41381c461caf53d5452005a60ac9","pinned_flux3_comfy_revision":"9d36114cf7a2e03a45c28f5cc4987d20ebfdb6c1"}'
}

runtime_print_summary_extra() {
  echo "pull the FLUX.2 default model:   ${BIN_DIR}/models-pull --model flux2-klein-4b"
  echo "pull the FLUX 3 default model:   ${BIN_DIR}/models-pull --model flux3-klein"
  echo "gated repositories (9B, FLUX 3 and its Comfy files, Qwen3-4B-abliterated) need HF_TOKEN with the licenses accepted"
  echo "other weights, by option:        ${BIN_DIR}/models-pull --model flux3-klein --model-precision int8 --text-encoder-precision int8 --prompt-enhancer official"
}

RUNTIME_COMMON_ROOT="${MODOFORGE_RUNTIME_COMMON_ROOT:-$(dirname "$0")/../../../runtime-common}"
RUNTIME_COMMON_ROOT="$(cd "${RUNTIME_COMMON_ROOT}" && pwd)"
source "${RUNTIME_COMMON_ROOT}/scripts/install.sh"
installer_main "$@"

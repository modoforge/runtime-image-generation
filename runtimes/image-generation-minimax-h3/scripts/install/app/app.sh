#!/usr/bin/env bash

runtime_manifest_extra_json() {
  printf '{"upstream":"https://huggingface.co/MiniMaxAI/MiniMax-H3-Image","pinned_base_revision":"5f90473023975e6271b0ed1dd84c4e88e4bbc6d3","quantized_weights":"https://huggingface.co/Comfy-Org/MiniMax-H3-Image","pinned_comfy_revision":"0bb149f51e3156ed4b90dd45d5620346bfe1df8f","conditioner":"https://huggingface.co/MiniMaxAI/MiniMax-H3","pinned_conditioner_revision":"42ed227ee7df40d41602854ae760620d6eb651fe","pinned_comfy_conditioner_revision":"54472221d27c695fca9621b0c3ed52f06c4af707"}'
}

runtime_print_summary_extra() {
  echo "pull the default model with: ${BIN_DIR}/models-pull --model minimax-h3-image-pruned"
  echo "check quantized kernels with: ${BIN_DIR}/doctor"
}

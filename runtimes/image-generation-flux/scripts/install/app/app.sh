#!/usr/bin/env bash

runtime_manifest_extra_json() {
  printf '{"upstream":"https://huggingface.co/black-forest-labs","pinned_flux2_klein_4b_revision":"e7b7dc27f91deacad38e78976d1f2b499d76a294","pinned_flux3_klein_revision":"09561231f44e41381c461caf53d5452005a60ac9","pinned_flux3_comfy_revision":"9d36114cf7a2e03a45c28f5cc4987d20ebfdb6c1"}'
}

runtime_print_summary_extra() {
  echo "pull the FLUX.2 default model:   ${BIN_DIR}/models-pull --model flux2-klein-4b"
  echo "pull the FLUX 3 default model:   ${BIN_DIR}/models-pull --model flux3-klein"
  echo "gated repositories (9B, FLUX 3 and its Comfy files, Qwen3-4B-abliterated) need HF_TOKEN with the licenses accepted"
  echo "other weights, by option:        ${BIN_DIR}/models-pull --model flux3-klein --model-precision int8 --text-encoder-precision int8 --prompt-enhancer official"
}

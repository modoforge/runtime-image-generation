#!/usr/bin/env bash

runtime_manifest_extra_json() {
  printf '{"upstream":"https://huggingface.co/OpenMOSS-Team/MOSS-Image-SFT","pinned_sft_revision":"f972bd4b4b9e3852133cc5da954d87bc32cd8fb9","pinned_base_revision":"85975793d8b3d432f1b6e27f352abaa4c2a4c0d3","quantized_weights":"https://huggingface.co/Comfy-Org/MOSS-Image","pinned_comfy_revision":"2929efe3cdd506c0a430bcfca70a9a8d805cc095"}'
}

runtime_print_summary_extra() {
  echo "pull the default model with: ${BIN_DIR}/models-pull --model moss-image-sft"
  echo "check quantized kernels with: ${BIN_DIR}/doctor"
}

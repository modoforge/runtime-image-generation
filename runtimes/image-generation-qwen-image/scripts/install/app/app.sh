#!/usr/bin/env bash

runtime_manifest_extra_json() {
  printf '{"upstream":"https://huggingface.co/Qwen/Qwen-Image-2.1","pinned_base_revision":"d26bb61231c349cf6b7896fa83353113880e1ba3","pinned_turbo_revision":"fc13ba1986fcb905854dc8de2f52eee395f49b5b","pinned_comfy_revision":"aacf31a6d48e707f352ecba714cee0680da3479b"}'
}

runtime_print_summary_extra() {
  echo "pull the default model with: ${BIN_DIR}/models-pull --model qwen-image-2.1-turbo"
  echo "with its prompt rewriters:   ${BIN_DIR}/models-pull --model qwen-image-2.1-turbo --prompt-enhancer official"
}

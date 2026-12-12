#!/usr/bin/env bash

runtime_after_deps() {
  if ! installer_is_image_mode; then
    installer_python "${RUNTIME_DEPS_HOOK_DIR}/check_comfy_kitchen.py"
  fi
}

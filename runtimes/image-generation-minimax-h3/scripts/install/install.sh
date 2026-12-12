#!/usr/bin/env bash
set -euo pipefail

RUNTIME_DIR="$(cd "$(dirname "$0")/../.." && pwd)"
RUNTIME_COMMON_DIR="$(cd "${RUNTIME_DIR}/../../runtime-common" && pwd)"
export RUNTIME_DIR RUNTIME_COMMON_DIR
source "${RUNTIME_COMMON_DIR}/scripts/install/local/engine.sh"
installer_main "$@"

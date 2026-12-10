#!/usr/bin/env bash
# Install one runtime application layer into the system Python provided by a
# prebuilt ModoForge base image. Image installs must not create or use a venv,
# conda environment, or uv project environment.

set -euo pipefail

PACKAGE_ROOT="${1:-/opt/runtime}"
EXTRA="${2:-}"
IMAGE_PROFILE="${MODOFORGE_RUNTIME_PROFILE:-}"
IMAGE_PYTHON="${MODOFORGE_IMAGE_PYTHON:-python}"
GENERATED_CONSTRAINTS="$(mktemp)"
REPORT="$(mktemp)"
PROTECTED_BEFORE="$(mktemp)"
PROTECTED_AFTER="$(mktemp)"
IMAGE_APT_UPDATED=0
IMAGE_BUILD_PACKAGES_ADDED=()
readonly IMAGE_DEFAULT_PYTORCH_INDEX_BASE="https://download.pytorch.org/whl"
readonly IMAGE_CHINA_PYPI_INDEX_URL="https://pypi.tuna.tsinghua.edu.cn/simple"
readonly IMAGE_CHINA_PYPI_EXTRA_INDEX_URL="https://mirrors.aliyun.com/pypi/simple https://mirrors.cloud.tencent.com/pypi/simple"
readonly IMAGE_CHINA_PYTORCH_INDEX_BASE="https://mirrors.nju.edu.cn/pytorch/whl"
readonly IMAGE_CHINA_PYTORCH_FIND_LINKS_BASE="https://mirrors.aliyun.com/pytorch-wheels"
readonly IMAGE_CHINA_GITHUB_MIRROR="https://gh-proxy.com/"
readonly IMAGE_CHINA_HF_ENDPOINT="https://hf-mirror.com"

image_cleanup() {
    local exit_code=$?
    trap - EXIT
    if (( ${#IMAGE_BUILD_PACKAGES_ADDED[@]} > 0 )); then
        apt-get purge -y --auto-remove "${IMAGE_BUILD_PACKAGES_ADDED[@]}" || exit_code=$?
    fi
    if [[ "${IMAGE_APT_UPDATED}" == "1" ]]; then
        rm -rf /var/lib/apt/lists/*
    fi
    rm -f "${GENERATED_CONSTRAINTS}" "${REPORT}" \
        "${PROTECTED_BEFORE}" "${PROTECTED_AFTER}"
    exit "${exit_code}"
}
trap image_cleanup EXIT

: "${MODOFORGE_BASE_CUDA_TAG:?requires a ModoForge CUDA/CPU identity}"

[[ -z "${VIRTUAL_ENV:-}" && -z "${CONDA_PREFIX:-}" && \
    -z "${UV_PROJECT_ENVIRONMENT:-}" && -z "${PYTHONHOME:-}" && \
    -z "${PYTHONPATH:-}" ]] || {
  echo "runtime-image-install.sh must use the base image system Python, not a virtual environment" >&2
  exit 64
}

"${IMAGE_PYTHON}" - <<'PY'
import sys

if sys.prefix != sys.base_prefix:
    raise SystemExit(
        "runtime-image-install.sh must use the base image system Python, not a virtual environment"
    )
PY

[[ -f "${PACKAGE_ROOT}/pyproject.toml" ]] || {
  echo "runtime pyproject not found under: ${PACKAGE_ROOT}" >&2
  exit 64
}

RUNTIME_COMMON_ROOT="${MODOFORGE_RUNTIME_COMMON_ROOT:-}"
if [[ -z "${RUNTIME_COMMON_ROOT}" ]]; then
    for candidate in "${PACKAGE_ROOT}/../../runtime-common" "${PACKAGE_ROOT}/../runtime-common" "${PACKAGE_ROOT}/runtime-common"; do
        if [[ -f "${candidate}/pyproject.toml" ]]; then
            RUNTIME_COMMON_ROOT="${candidate}"
            break
        fi
    done
fi
[[ -n "${RUNTIME_COMMON_ROOT}" && -f "${RUNTIME_COMMON_ROOT}/pyproject.toml" ]] || {
    echo "runtime-common sources are required; set MODOFORGE_RUNTIME_COMMON_ROOT to their directory" >&2
    exit 64
}

HOOK="${PACKAGE_ROOT}/scripts/image-install-hook.sh"
image_apt_update() {
    if [[ "${IMAGE_APT_UPDATED}" == "0" ]]; then
        apt-get update
        IMAGE_APT_UPDATED=1
    fi
}

image_apt_install_runtime() {
    image_apt_update
    apt-get install -y --no-install-recommends "$@"
}

image_apt_install_build() {
    local package
    local -a missing=()
    for package in "$@"; do
        if ! dpkg-query -W -f='${db:Status-Abbrev}' "${package}" 2>/dev/null | grep -q '^ii '; then
            missing+=("${package}")
        fi
    done
    (( ${#missing[@]} > 0 )) || return 0
    image_apt_update
    apt-get install -y --no-install-recommends "${missing[@]}"
    IMAGE_BUILD_PACKAGES_ADDED+=("${missing[@]}")
}

image_require_cpp_compiler() {
    command -v c++ >/dev/null 2>&1 || {
        echo "runtime image dependency build requires a C++ compiler" >&2
        return 64
    }
}

image_require_cuda_toolkit() {
    CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
    [[ -x "${CUDA_HOME}/bin/nvcc" ]] || {
        echo "runtime image dependency build requires nvcc under CUDA_HOME=${CUDA_HOME}" >&2
        return 64
    }
    export CUDA_HOME
    export PATH="${CUDA_HOME}/bin:${PATH}"
}

image_pip_install() {
    "${IMAGE_PYTHON}" -m pip install --constraint "${GENERATED_CONSTRAINTS}" "$@"
}

image_apply_github_mirror() {
    local mirror="${MODOFORGE_GITHUB_MIRROR:-}"
    [[ -n "${mirror}" ]] || return 0
    [[ "${mirror}" == */ ]] || mirror="${mirror}/"
    echo "info: routing github.com clones through ${mirror}" >&2
    export GIT_CONFIG_GLOBAL=/dev/null
    export GIT_CONFIG_COUNT=2
    export GIT_CONFIG_KEY_0="url.${mirror}https://github.com/.insteadOf"
    export GIT_CONFIG_VALUE_0="https://github.com/"
    export GIT_CONFIG_KEY_1="url.${mirror}https://github.com/.insteadOf"
    export GIT_CONFIG_VALUE_1="git@github.com:"
}

image_apply_network_mirrors() {
    local china_mirrors="${MODOFORGE_USE_CHINA_MIRRORS:-0}"
    case "${china_mirrors}" in
        1|true|TRUE|yes|YES)
            : "${PIP_INDEX_URL:=${IMAGE_CHINA_PYPI_INDEX_URL}}"
            : "${PIP_EXTRA_INDEX_URL:=${IMAGE_CHINA_PYPI_EXTRA_INDEX_URL}}"
            : "${MODOFORGE_PYTORCH_INDEX_BASE:=${IMAGE_CHINA_PYTORCH_INDEX_BASE}}"
            : "${MODOFORGE_PYTORCH_FIND_LINKS_BASE:=${IMAGE_CHINA_PYTORCH_FIND_LINKS_BASE}}"
            : "${MODOFORGE_GITHUB_MIRROR:=${IMAGE_CHINA_GITHUB_MIRROR}}"
            if [[ -z "${MODOFORGE_HF_ENDPOINT:-}" && -z "${HF_ENDPOINT:-}" ]]; then
                MODOFORGE_HF_ENDPOINT="${IMAGE_CHINA_HF_ENDPOINT}"
            fi
            ;;
        ''|0|false|FALSE|no|NO) ;;
        *)
            echo "MODOFORGE_USE_CHINA_MIRRORS must be a boolean value; got ${china_mirrors}" >&2
            return 64
            ;;
    esac

    if [[ -n "${MODOFORGE_PYPI_INDEX_URL:-}" ]]; then
        PIP_INDEX_URL="${MODOFORGE_PYPI_INDEX_URL}"
    fi
    if [[ -n "${MODOFORGE_PYPI_EXTRA_INDEX_URL:-}" ]]; then
        PIP_EXTRA_INDEX_URL="${MODOFORGE_PYPI_EXTRA_INDEX_URL}"
    fi
    MODOFORGE_PYTORCH_INDEX_BASE="${MODOFORGE_PYTORCH_INDEX_BASE:-${IMAGE_DEFAULT_PYTORCH_INDEX_BASE}}"
    MODOFORGE_PYTORCH_INDEX_BASE="${MODOFORGE_PYTORCH_INDEX_BASE%/}"
    MODOFORGE_PYTORCH_FIND_LINKS_BASE="${MODOFORGE_PYTORCH_FIND_LINKS_BASE:-}"
    MODOFORGE_PYTORCH_FIND_LINKS_BASE="${MODOFORGE_PYTORCH_FIND_LINKS_BASE%/}"
    if [[ -n "${MODOFORGE_HF_ENDPOINT:-}" && -z "${HF_ENDPOINT:-}" ]]; then
        HF_ENDPOINT="${MODOFORGE_HF_ENDPOINT}"
    elif [[ -n "${HF_ENDPOINT:-}" && -z "${MODOFORGE_HF_ENDPOINT:-}" ]]; then
        MODOFORGE_HF_ENDPOINT="${HF_ENDPOINT}"
    fi

    [[ -z "${PIP_INDEX_URL:-}" ]] || export PIP_INDEX_URL
    [[ -z "${PIP_EXTRA_INDEX_URL:-}" ]] || export PIP_EXTRA_INDEX_URL
    export MODOFORGE_PYTORCH_INDEX_BASE MODOFORGE_PYTORCH_FIND_LINKS_BASE
    export MODOFORGE_GITHUB_MIRROR MODOFORGE_HF_ENDPOINT HF_ENDPOINT
}

image_apply_network_mirrors
image_apply_github_mirror

if { grep -q 'git+' "${PACKAGE_ROOT}/pyproject.toml" || \
    { [[ -f "${HOOK}" ]] && grep -q 'image_checkout' "${HOOK}"; }; } \
    && ! command -v git >/dev/null 2>&1; then
    image_apt_install_build git
fi

"${IMAGE_PYTHON}" - <<'PY'
import importlib.metadata
import os
import platform

import numpy
import torch


def distribution_version(name):
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "none"


print(
    "info: base environment: "
    f"python={platform.python_version()} "
    f"numpy={numpy.__version__} "
    f"torch={torch.__version__} "
    f"torchaudio={distribution_version('torchaudio')} "
    f"torchvision={distribution_version('torchvision')} "
    f"torchcodec={distribution_version('torchcodec')} "
    f"triton={distribution_version('triton')} "
    f"cuda={torch.version.cuda or 'none'} "
    f"cuda_tag={os.environ['MODOFORGE_BASE_CUDA_TAG']}"
)

assert torch.from_numpy(numpy.zeros(1, dtype=numpy.float32)).numpy()[0] == 0
PY

"${IMAGE_PYTHON}" - <<'PY' > "${GENERATED_CONSTRAINTS}"
import importlib.metadata
import re

protected = {"torch", "torchaudio", "torchcodec", "torchvision", "triton"}
for distribution in importlib.metadata.distributions():
    name = re.sub(r"[-_.]+", "-", distribution.metadata.get("Name", "")).lower()
    if name in protected or name.startswith("nvidia-"):
        print(f"{name}=={distribution.version}")
PY

cp "${GENERATED_CONSTRAINTS}" "${PROTECTED_BEFORE}"

image_checkout() {
    local repository="$1"
    local revision="$2"
    local destination="$3"
    git clone --filter=blob:none --no-checkout "${repository}" "${destination}"
    git -C "${destination}" checkout --detach "${revision}"
    rm -rf "${destination}/.git"
}

image_filtered_requirements() {
    local source="$1"
    local destination="$2"
    grep -Ev '^(--extra-index-url|torch|torchaudio|torchvision|torchcodec|triton)([<>=!~[:space:]].*)?$' \
        "${source}" > "${destination}"
}

image_write_runtime_contract() {
    local runtime_name="${MODOFORGE_RUNTIME_NAME:?runtime image must declare MODOFORGE_RUNTIME_NAME}"
    local default_profile="cuda"
    [[ "${MODOFORGE_BASE_CUDA_TAG}" != "cpu" ]] || default_profile="cpu"
    IMAGE_PROFILE="${IMAGE_PROFILE:-${default_profile}}"

    env \
        IMAGE_INSTALL_DIR="${PACKAGE_ROOT}" \
        IMAGE_RUNTIME_NAME="${runtime_name}" \
        IMAGE_PROFILE="${IMAGE_PROFILE}" \
        IMAGE_CUDA_TAG="${MODOFORGE_BASE_CUDA_TAG}" \
        "${IMAGE_PYTHON}" - <<'PY'
import argparse
import datetime
import importlib
import importlib.metadata
import json
import os
import pathlib
import shlex
import subprocess
import sys

install_dir = pathlib.Path(os.environ["IMAGE_INSTALL_DIR"])
runtime_name = os.environ["IMAGE_RUNTIME_NAME"]
package = f"modoforge-{runtime_name}-runtime"
distribution = importlib.metadata.distribution(package)
entrypoint = next(
    (
        item
        for item in distribution.entry_points
        if item.group == "console_scripts" and item.name == package
    ),
    None,
)
if entrypoint is None:
    raise SystemExit(f"runtime distribution must declare the {package!r} console script")
module = entrypoint.value.split(":", 1)[0].rsplit(".", 1)[0]
normalized_name = runtime_name.replace("-", "_")
runtime_home_env = f"MODOFORGE_{normalized_name.upper()}_HOME"
runtime_third_party_env = f"MODOFORGE_{normalized_name.upper()}_THIRD_PARTY"
bin_dir = install_dir / "bin"
bin_dir.mkdir(parents=True, exist_ok=True)


def shell_default(name: str, value: str) -> str:
    return f': "${{{name}:={value}}}"\nexport {name}\n'


main_launcher = bin_dir / package
main_launcher.write_text(
    "#!/usr/bin/env bash\nset -euo pipefail\n"
    + shell_default("MODOFORGE_HOME", "/opt/modoforge")
    + shell_default("MODOFORGE_MODELS_DIR", "/models")
    + shell_default(runtime_home_env, str(install_dir))
    + shell_default(runtime_third_party_env, str(install_dir / "third_party"))
    + f"export MODOFORGE_RUNTIME_PROFILE={shlex.quote(os.environ['IMAGE_PROFILE'])}\n"
    + f"exec {shlex.quote(sys.executable)} -m {shlex.quote(module)} \"$@\"\n",
    encoding="utf-8",
)
main_launcher.chmod(0o755)

image_entrypoint = bin_dir / "runtime-entrypoint"
image_entrypoint.write_text(
    "#!/usr/bin/env bash\nset -euo pipefail\n"
    f'exec "$(dirname "$0")/{package}" "$@"\n',
    encoding="utf-8",
)
image_entrypoint.chmod(0o755)

cli_module = importlib.import_module(f"{module}.cli")
if hasattr(cli_module, "build_cli"):
    parser = cli_module.build_cli().parser
elif hasattr(cli_module, "build_parser"):
    parser = cli_module.build_parser()
else:
    raise SystemExit(f"runtime CLI has no parser factory: {module}.cli")

commands: dict[str, tuple[str, ...]] = {}
for action in parser._actions:
    if not isinstance(action, argparse._SubParsersAction):
        continue
    for command, command_parser in action.choices.items():
        commands[command] = (command,)
        for child_action in command_parser._actions:
            if not isinstance(child_action, argparse._SubParsersAction):
                continue
            for child in child_action.choices:
                commands[f"{command}-{child}"] = (command, child)

for name, arguments in sorted(commands.items()):
    launcher = bin_dir / name
    rendered = " ".join(shlex.quote(argument) for argument in arguments)
    launcher.write_text(
        "#!/usr/bin/env bash\nset -euo pipefail\n"
        f'exec "$(dirname "$0")/{package}" {rendered} "$@"\n',
        encoding="utf-8",
    )
    launcher.chmod(0o755)

profile = os.environ["IMAGE_PROFILE"]
cuda_tag = os.environ["IMAGE_CUDA_TAG"]
dependencies = sorted(
    f"{item.metadata['Name']}=={item.version}"
    for item in importlib.metadata.distributions()
    if item.metadata.get("Name")
)
manifest = {
    "package": package,
    "profile": profile,
    "mode": "image",
    "bin": str(bin_dir),
    "modoforgeHome": "/opt/modoforge",
    "installDir": str(install_dir),
    "python": {
        "executable": sys.executable,
        "version": subprocess.check_output(
            [sys.executable, "-c", "import platform; print(platform.python_version())"],
            text=True,
        ).strip(),
    },
    "installed_at": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    "runtime": {
        "name": runtime_name,
        "package": package,
        "version": distribution.version,
    },
    "dependencies": dependencies,
}
if cuda_tag != "cpu":
    manifest["cudaTag"] = cuda_tag
manifest_path = install_dir / "manifest.json"
temporary = manifest_path.with_name(manifest_path.name + ".tmp")
temporary.write_text(json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
temporary.replace(manifest_path)
PY

    local image_package
    image_package="modoforge-${runtime_name}-runtime"
    "${PACKAGE_ROOT}/bin/${image_package}" manifest install \
        --input "${PACKAGE_ROOT}/manifest.json" \
        --output "${PACKAGE_ROOT}/manifest.json"
}

if [[ -f "${HOOK}" ]]; then
    # Hooks install every runtime-owned source, Python dependency, native runtime
    # library, and compiled extension needed by the image. They use this system
    # Python and must leave the protected base distributions unchanged.
    source "${HOOK}"
    runtime_image_install_dependencies
fi

install_args=(--constraint "${GENERATED_CONSTRAINTS}" --report "${REPORT}")
[[ ! -f "${PACKAGE_ROOT}/constraints.txt" ]] || \
  install_args+=(--constraint "${PACKAGE_ROOT}/constraints.txt")

target="${PACKAGE_ROOT}"
[[ -z "${EXTRA}" ]] || target="${PACKAGE_ROOT}[${EXTRA}]"
"${IMAGE_PYTHON}" -m pip install "${install_args[@]}" "${RUNTIME_COMMON_ROOT}" "${target}"

REPORT="${REPORT}" "${IMAGE_PYTHON}" - <<'PY'
import json
import os
import re

protected = {"torch", "torchaudio", "torchcodec", "torchvision", "triton"}
with open(os.environ["REPORT"], encoding="utf-8") as stream:
    report = json.load(stream)
installed = {
    re.sub(r"[-_.]+", "-", item["metadata"]["name"]).lower()
    for item in report.get("install", [])
}
forbidden = sorted(
    name for name in installed if name in protected or name.startswith("nvidia-")
)
if forbidden:
    raise SystemExit(
        "runtime layer attempted to install protected base distributions: "
        + ", ".join(forbidden)
    )
PY

"${IMAGE_PYTHON}" -m pip check

# NumPy is runtime-owned and may differ from the base pin. Verify that the
# selected final version still interoperates with the protected Torch wheel.
"${IMAGE_PYTHON}" - <<'PY'
import numpy
import torch

array = numpy.zeros(1, dtype=numpy.float32)
tensor = torch.from_numpy(array)
assert tensor.numpy()[0] == 0
PY

"${IMAGE_PYTHON}" - <<'PY' > "${PROTECTED_AFTER}"
import importlib.metadata
import re

protected = {"torch", "torchaudio", "torchcodec", "torchvision", "triton"}
for distribution in importlib.metadata.distributions():
    name = re.sub(r"[-_.]+", "-", distribution.metadata.get("Name", "")).lower()
    if name in protected or name.startswith("nvidia-"):
        print(f"{name}=={distribution.version}")
PY
diff -u "${PROTECTED_BEFORE}" "${PROTECTED_AFTER}"
image_write_runtime_contract

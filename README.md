# runtime-image-generation

Standalone ModoForge runtimes are under `runtimes/`. Each directory includes
its installer, manifest, and Python package.

Clone with `git clone --recurse-submodules https://github.com/modoforge/runtime-image-generation.git`.
After switching branches run `git submodule update --init`.

## Shared source and installation

This repository pins one `runtime-common/` submodule. Run
`git submodule update --init` after cloning or changing branches. To upgrade
the shared code, update the submodule pointer and test the affected runtimes.

Local installers install both source projects into the selected profile's
environment. The image builder passes the pinned shared checkout as a
separate BuildKit context and installs both projects into the base Python.

Each runtime declares its dependencies and references `../../runtime-common`
from its own `pyproject.toml`. Run `uv sync --locked` in a runtime directory
with a `uv.lock` to reproduce its development environment. Use the runtime's
profile installer for deployment-specific dependency constraints.

## Runtime images

From this repository root, initialize the submodule and run the shared
builder with Python 3.11 or newer.

```bash
git submodule update --init runtime-common
python3 runtime-common/scripts/build_runtime_image.py --repo . --runtime image-generation-flux --profile cuda --dry-run
```

Run the command without `--dry-run` to build and load the image locally.

Image variants come from each runtime's `pyproject.toml`.
Validate local declarations with the first command. To also check compatibility
against a local checkout of the four base matrices, use the second command.
CI uses the latest main commit of `modoforge/runtime-base-images`.

```bash
python3 runtime-common/scripts/runtime_config.py check .
python3 runtime-common/scripts/runtime_config.py check . --base-images-dir ../runtime-base-images
```

Run **Build runtime image** from Actions with a runtime and profile. The
default run builds and checks a local image. To publish to GHCR, select
`main`, enable `publish` and leave `platform` empty to verify all declared
platforms. See [image publication](runtime-common/runtime-config.md#publishing-runtime-images)
for tags and permissions. CUDA inference needs a separate GPU smoke test.

These runtimes require a Python 3.12 base with Torch 2.13.0 and TorchVision 0.28.0.

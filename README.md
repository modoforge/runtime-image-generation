# runtime-image-generation

Standalone ModoForge runtimes are under `runtimes/`. Each directory includes
its installer, manifest, and Python package.

Clone with `git clone --recurse-submodules https://github.com/modoforge/runtime-image-generation.git`.
After switching branches run `git submodule update --init`.
For shared changes and upgrades, follow the [pinned common workflow](runtime-common/README.md)
and run `python runtime-common/scripts/sync_packages.py . --check` before committing.

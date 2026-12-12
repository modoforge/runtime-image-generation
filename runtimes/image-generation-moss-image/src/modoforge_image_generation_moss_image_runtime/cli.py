"""CLI entrypoint for modoforge-image-generation-moss-image-runtime."""

from __future__ import annotations

import argparse

from modoforge_runtime_common.runtime_cli import RuntimeCLI

from modoforge_image_generation_moss_image_runtime.commands import (
    doctor,
    generate,
    server,
)
from modoforge_image_generation_moss_image_runtime.manifest import component_catalog, model_scan_rules
from modoforge_image_generation_moss_image_runtime.providers.lora import lora_catalog
from modoforge_image_generation_moss_image_runtime.runtime import (
    RUNTIME,
    configure_runtime_environment,
)


def build_cli() -> RuntimeCLI:
    cli = RuntimeCLI(
        RUNTIME,
        prog="modoforge-image-generation-moss-image-runtime",
        configure_environment=configure_runtime_environment,
        prepare_arguments=_prepare_arguments,
    )
    cli.register_command(
        "generate",
        add_arguments=generate.add_arguments,
        run=generate.run,
        help="generate an image from a caption, tag sequence or layout",
    )
    cli.register_command(
        "server",
        add_arguments=server.add_arguments,
        run=server.run,
        help="run the persistent image generation service",
    )
    cli.register_doctor(doctor.CHECKS, environment_checks=doctor.ENVIRONMENT_CHECKS)
    cli.register_manifest_provider()
    cli.register_manifest_install()
    cli.register_providers_list()
    cli.register_model_list(model_scan_rules(RUNTIME.models_root))
    cli.register_component_models(component_catalog(RUNTIME.models_root))
    cli.register_loras(lora_catalog)
    return cli


def _prepare_arguments(args: argparse.Namespace) -> None:
    if not hasattr(args, "device") or getattr(args, "command", None) == "server":
        return
    from modoforge_image_generation_moss_image_runtime.device import resolve_device

    args.device = resolve_device(args.device)


def main(argv: list[str] | None = None) -> int:
    return build_cli().run(argv)


__all__ = ["build_cli", "main"]

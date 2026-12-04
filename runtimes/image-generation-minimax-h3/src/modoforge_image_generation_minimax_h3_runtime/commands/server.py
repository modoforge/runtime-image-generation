"""Persistent MiniMax-H3-Image image generation server command."""

from __future__ import annotations

import argparse
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from modoforge_runtime_common.memory_env import parse_memory_size
from modoforge_runtime_server_common.core.errors import InvalidRequestError
from modoforge_runtime_server_common.image_generation.server import (
    add_arguments as add_server_arguments,
)
from modoforge_runtime_server_common.image_generation.server import (
    read_load_options,
    run_server,
)
from modoforge_runtime_server_common.image_generation.service import EngineSession

from modoforge_image_generation_minimax_h3_runtime.device import resolve_device
from modoforge_image_generation_minimax_h3_runtime.manifest import COMPONENT_OPTION_KEYS
from modoforge_image_generation_minimax_h3_runtime.param import (
    ATTENTION_BACKENDS,
    MEMORY_PLANS,
    PARAMS,
)
from modoforge_image_generation_minimax_h3_runtime.providers import (
    get_h3_image_provider,
)
from modoforge_image_generation_minimax_h3_runtime.providers.lora import (
    parse_lora_selections,
)
from modoforge_image_generation_minimax_h3_runtime.runtime import RUNTIME

LOAD_OPTION_KEYS = ("device", "memory_plan", "shared_gpu_memory", "attention_backend", *COMPONENT_OPTION_KEYS, "loras")


def add_arguments(parser: argparse.ArgumentParser) -> None:
    add_server_arguments(parser, register_runtime_arguments=_register_runtime_arguments)


def _register_runtime_arguments(parser: argparse.ArgumentParser) -> None:
    RUNTIME.parameters.register_arguments(parser, "server")


def run(args: argparse.Namespace) -> int:
    if args.server_command != "run":
        raise InvalidRequestError("unsupported server command")
    if args.batch_size != 1:
        raise InvalidRequestError("MiniMax-H3-Image server concurrency must be 1")
    load_options = resolve_load_options(
        read_load_options(args.load_options_file),
        device=args.device,
        memory_plan=args.memory_plan,
        shared_gpu_memory=args.shared_gpu_memory,
        attention_backend=args.attention_backend,
        component_options={key: getattr(args, key) for key in COMPONENT_OPTION_KEYS},
        loras=tuple(args.lora),
    )
    provider = get_h3_image_provider(args.provider)
    engine = provider.create_engine(
        model=args.model,
        component_options=load_options["component_options"],
        device=load_options["device"],
        memory_plan=load_options["memory_plan"],
        shared_gpu_memory=load_options["shared_gpu_memory"],
        attention_backend=load_options["attention_backend"],
        loras=load_options["loras"],
    )
    try:
        engine.preload()
        engine.warm()
        session = EngineSession(
            provider_name=args.provider, model=args.model, engine=engine, params=PARAMS,
        )
    except BaseException:
        engine.close()
        raise
    return run_server(
        args,
        session,
        runtime=RUNTIME.name,
        resolved_device=engine.device,
        title="ModoForge MiniMax-H3-Image Image Generation Runtime",
        load_options={
            "device": engine.device,
            "dtype": engine.dtype_name,
            **engine.placement,
            "attention_backend": engine.attention_backend,
            **engine.component_options,
            "components": engine.components,
            "pruned": engine.pruned,
            "loras": [{"id": item.id, "scale": item.scale} for item in engine.loras],
        },
        generations_directory=_generations_dir() / "records",
    )


def _generations_dir() -> Path:
    path = RUNTIME.models_root / "generations"
    path.mkdir(parents=True, exist_ok=True)
    return path


def resolve_load_options(
    options: dict[str, Any],
    *,
    device: str,
    memory_plan: str,
    shared_gpu_memory: str | None,
    attention_backend: str,
    component_options: Mapping[str, Any],
    loras: tuple[str, ...],
) -> dict[str, Any]:
    """Merge the load-options file over CLI flags and validate the startup options.

    Component options are checked against the model when the engine is created.
    """
    unsupported = sorted(set(options) - set(LOAD_OPTION_KEYS))
    if unsupported:
        raise InvalidRequestError(f"unsupported MiniMax-H3-Image load options: {unsupported}")
    resolved_device = options.get("device", device)
    if not isinstance(resolved_device, str):
        raise InvalidRequestError("MiniMax-H3-Image load option device must be a string")
    shared = options.get("shared_gpu_memory", shared_gpu_memory)
    if shared is not None and not isinstance(shared, str):
        raise InvalidRequestError("MiniMax-H3-Image load option shared_gpu_memory must be a size string such as 8G")
    choices = {
        "memory_plan": (options.get("memory_plan", memory_plan), MEMORY_PLANS),
        "attention_backend": (options.get("attention_backend", attention_backend), ATTENTION_BACKENDS),
    }
    for name, (value, allowed) in choices.items():
        if value not in allowed:
            raise InvalidRequestError(f"MiniMax-H3-Image load option {name} must be one of {list(allowed)}")
    raw_loras = options.get("loras", loras)
    if not isinstance(raw_loras, (list, tuple)):
        raise InvalidRequestError("MiniMax-H3-Image load option loras must be a list")
    return {
        "device": resolve_device(resolved_device),
        "memory_plan": choices["memory_plan"][0],
        "shared_gpu_memory": parse_memory_size(shared) if shared else 0,
        "attention_backend": choices["attention_backend"][0],
        "component_options": {key: options.get(key, component_options[key]) for key in COMPONENT_OPTION_KEYS},
        "loras": parse_lora_selections(tuple(raw_loras)),
    }


__all__ = ["LOAD_OPTION_KEYS", "add_arguments", "resolve_load_options", "run"]

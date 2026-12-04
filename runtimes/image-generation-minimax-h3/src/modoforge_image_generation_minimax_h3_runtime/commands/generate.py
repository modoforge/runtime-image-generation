"""``generate`` subcommand."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from modoforge_runtime_common.memory_env import parse_memory_size

from modoforge_image_generation_minimax_h3_runtime.manifest import COMPONENT_OPTION_KEYS
from modoforge_image_generation_minimax_h3_runtime.providers import (
    get_h3_image_provider,
)
from modoforge_image_generation_minimax_h3_runtime.runtime import RUNTIME


def add_arguments(parser: argparse.ArgumentParser) -> None:
    RUNTIME.parameters.register_arguments(parser, "generate")


def run(args: argparse.Namespace) -> int:
    result = get_h3_image_provider(args.provider).generate(
        model=args.model,
        component_options={key: getattr(args, key) for key in COMPONENT_OPTION_KEYS},
        device=args.device,
        prompt=args.prompt,
        output=Path(args.output),
        memory_plan=args.memory_plan,
        shared_gpu_memory=parse_memory_size(args.shared_gpu_memory) if args.shared_gpu_memory else 0,
        attention_backend=args.attention_backend,
        loras=tuple(args.lora),
        references=tuple(args.reference),
        height=args.height,
        width=args.width,
        aspect_ratio=args.aspect_ratio,
        resolution_tier=args.resolution_tier,
        seed=args.seed,
    )
    text = json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    if args.result_json:
        result_path = Path(args.result_json).expanduser().resolve()
        result_path.parent.mkdir(parents=True, exist_ok=True)
        result_path.write_text(text, encoding="utf-8")
    else:
        print(text, end="")
    return 0


__all__ = ["add_arguments", "run"]

"""``generate`` subcommand."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from modoforge_runtime_common.memory_env import parse_memory_size

from modoforge_image_generation_moss_image_runtime.manifest import COMPONENT_OPTION_KEYS
from modoforge_image_generation_moss_image_runtime.providers import (
    get_moss_image_provider,
)
from modoforge_image_generation_moss_image_runtime.runtime import RUNTIME


def add_arguments(parser: argparse.ArgumentParser) -> None:
    RUNTIME.parameters.register_arguments(parser, "generate")


def run(args: argparse.Namespace) -> int:
    result = get_moss_image_provider(args.provider).generate(
        model=args.model,
        component_options={key: getattr(args, key) for key in COMPONENT_OPTION_KEYS},
        device=args.device,
        output=Path(args.output),
        memory_plan=args.memory_plan,
        shared_gpu_memory=parse_memory_size(args.shared_gpu_memory) if args.shared_gpu_memory else 0,
        prompt_enhancer=args.prompt_enhancer,
        prompt=args.prompt,
        layout=args.layout,
        loras=tuple(args.lora),
        negative_prompt=args.negative_prompt,
        height=args.height,
        width=args.width,
        aspect_ratio=args.aspect_ratio,
        resolution_tier=args.resolution_tier,
        seed=args.seed,
        num_inference_steps=args.num_inference_steps,
        guidance_scale=args.guidance_scale,
        uncond_skip_layers=args.uncond_skip_layers,
        slg_layers=args.slg_layers,
        slg_scale=args.slg_scale,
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

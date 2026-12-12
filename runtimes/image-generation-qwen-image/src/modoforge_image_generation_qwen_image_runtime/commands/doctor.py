"""``doctor`` subcommand checks."""

from __future__ import annotations

import argparse

from modoforge_runtime_common.comfy_quant import kernel_report
from modoforge_runtime_common.components import check_components
from modoforge_runtime_common.memory_env import check_memory, check_plan_requirements

from modoforge_image_generation_qwen_image_runtime.manifest import (
    DEFAULT_MODEL,
    MODELS_BY_ID,
    PROVIDER_NAMES,
    component_catalog,
)
from modoforge_image_generation_qwen_image_runtime.providers import (
    get_qwen_image_provider,
)
from modoforge_image_generation_qwen_image_runtime.providers.lora import lora_catalog
from modoforge_image_generation_qwen_image_runtime.runtime import RUNTIME


def check_runtime(_args: argparse.Namespace) -> int:
    print(f"models root: {RUNTIME.models_root}")
    return 0


def check_kernels(args: argparse.Namespace) -> int:
    """Quantized components need comfy-kitchen; formats without a native kernel here run through dequantization."""
    try:
        report = kernel_report()
    except ImportError:
        print("comfy-kitchen: MISSING (quantized components unavailable)")
        return 1 if args.environment_only else 0
    backends = ", ".join(sorted(name for name, available in report["backends"].items() if available)) or "none"
    native = ", ".join(report["native"]) or "none"
    fallback = ", ".join(report["fallback"]) or "none"
    capability = report["cuda_capability"]
    sm = "no CUDA device" if capability is None else f"sm{capability[0]}{capability[1]}"
    print(f"comfy-kitchen {report['version']}: backends {backends}; {sm}; native kernels: {native}; dequantize fallback: {fallback}")
    return 0


def check_models(_args: argparse.Namespace) -> int:
    return check_components(component_catalog(RUNTIME.models_root))


def check_loras(_args: argparse.Namespace) -> int:
    catalog = lora_catalog()
    for record, status in catalog.records():
        state = "READY" if catalog.downloaded(record) else "MISSING"
        print(f"lora {record.id} [{record.role}/{record.category}, {status}]: {state}")
    return 0


def check_memory_plans(_args: argparse.Namespace) -> int:
    return check_plan_requirements(f"model {DEFAULT_MODEL}", MODELS_BY_ID[DEFAULT_MODEL]["memory"])


def check_providers(args: argparse.Namespace) -> int:
    result = 0
    for name in PROVIDER_NAMES:
        ok, message = get_qwen_image_provider(name).health_check(environment_only=args.environment_only)
        print(f"provider {name}: {'OK' if ok else 'MISSING'} ({message})")
        if not ok:
            result = 1
    return result


ENVIRONMENT_CHECKS = (check_runtime, check_kernels, check_providers)
CHECKS = (check_runtime, check_kernels, check_models, check_loras, check_memory, check_memory_plans, check_providers)


__all__ = ["CHECKS", "ENVIRONMENT_CHECKS"]

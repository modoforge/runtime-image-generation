"""``doctor`` subcommand checks."""

from __future__ import annotations

import argparse
import os

from modoforge_runtime_common.comfy_quant import kernel_report
from modoforge_runtime_common.components import check_components
from modoforge_runtime_common.memory_env import check_memory, check_plan_requirements

from modoforge_image_generation_flux_runtime.manifest import (
    DEFAULT_MODELS_BY_FAMILY,
    GATED_REPOS,
    MODELS_BY_ID,
    PROVIDER_NAMES,
    component_catalog,
)
from modoforge_image_generation_flux_runtime.providers import get_flux_provider
from modoforge_image_generation_flux_runtime.providers.lora import lora_catalog
from modoforge_image_generation_flux_runtime.runtime import RUNTIME


def check_runtime(_args: argparse.Namespace) -> int:
    print(f"models root: {RUNTIME.models_root}")
    token = "present" if os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") else "absent"
    print(f"HF_TOKEN: {token} (needed for gated repositories: {', '.join(sorted(GATED_REPOS))})")
    return 0


def check_kernels(args: argparse.Namespace) -> int:
    """Which comfy-kitchen formats run natively on this GPU (quantized components)."""
    try:
        info = kernel_report()
    except ImportError:
        print("comfy-kitchen: not installed (quantized components unavailable; bf16 ones unaffected)")
        return 1 if args.environment_only else 0
    backends = ", ".join(name for name, available in info["backends"].items() if available) or "none"
    capability = info.get("cuda_capability")
    print(f"comfy-kitchen {info['version']}: backends {backends}; cuda capability {capability}")
    print(f"native kernels: {', '.join(info['native']) or 'none'}")
    if info["fallback"]:
        print(f"fallback (dequantize per matmul): {', '.join(info['fallback'])}")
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
    for model_id in DEFAULT_MODELS_BY_FAMILY.values():
        check_plan_requirements(f"model {model_id}", MODELS_BY_ID[model_id]["memory"])
    return 0


def check_providers(args: argparse.Namespace) -> int:
    result = 0
    for name in PROVIDER_NAMES:
        ok, message = get_flux_provider(name).health_check(environment_only=args.environment_only)
        print(f"provider {name}: {'OK' if ok else 'MISSING'} ({message})")
        if not ok:
            result = 1
    return result


ENVIRONMENT_CHECKS = (check_runtime, check_kernels, check_providers)
CHECKS = (check_runtime, check_kernels, check_models, check_loras, check_memory, check_memory_plans, check_providers)


__all__ = ["CHECKS", "ENVIRONMENT_CHECKS"]

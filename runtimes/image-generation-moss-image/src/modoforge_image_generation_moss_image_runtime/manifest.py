"""Provider, model, weight-component, LoRA catalogue and model-scan declarations for MOSS-Image.

One provider serves both models, the Base and the SFT checkpoint. A model is assembled from
components: its ``component_options`` map the weight options to the transformer and the
Qwen3.5-9B text encoder files they select; every component is a published artefact. Quantized
components come straight from Comfy-Org's comfy-kitchen formats, and every text encoder file is
a complete Qwen3.5-9B so the same weights double as the optional prompt enhancer.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from modoforge_runtime_common.components import ComponentCatalog, component_roles
from modoforge_runtime_common.lora import LoraRecord, LoraSource
from modoforge_runtime_common.memory_plan import (
    DEMAND_CLAIM,
    DEMAND_WHOLE,
    DEMAND_YIELD,
    MIB,
    PLAN_LEVELS,
    Unit,
    declared_unit,
    plan_requirements,
    stack_memory,
)
from modoforge_runtime_common.model_scan import ModelScanRule
from modoforge_runtime_protocol.components import option_keys, resolve_components

KIND = "image-generation"
PROVIDER = "moss-image"
PROVIDER_NAMES = (PROVIDER,)

WORKFLOW_BASE = "base"
WORKFLOW_SFT = "sft"
WORKFLOWS = (WORKFLOW_BASE, WORKFLOW_SFT)

TEXT_ENCODER_OFFICIAL = "official"
TEXT_ENCODER_HERETIC = "heretic"

BASE_REPO = "OpenMOSS-Team/MOSS-Image-Base"
BASE_REVISION = "85975793d8b3d432f1b6e27f352abaa4c2a4c0d3"
SFT_REPO = "OpenMOSS-Team/MOSS-Image-SFT"
SFT_REVISION = "f972bd4b4b9e3852133cc5da954d87bc32cd8fb9"
COMFY_REPO = "Comfy-Org/MOSS-Image"
COMFY_REVISION = "2929efe3cdd506c0a430bcfca70a9a8d805cc095"
HERETIC_REPO = "pottokao/MOSS-Image-Text-Encoder-Heretic"
HERETIC_REVISION = "9f4a2b4034a87b04a9d51904fd8084edfa11cf29"
NSFW_LORA_REPO = "axiomofmind/Moss-image-nsfw-uncensored-lora"
NSFW_LORA_REVISION = "5f24e258ebb2a7d8aa77ee4940504dd57b54d5b9"

APACHE_LICENSE = "Apache-2.0"
LICENSE_SOURCE = f"https://huggingface.co/{BASE_REPO}/blob/{BASE_REVISION}/LICENSE"

LORAS_DIRNAME = "loras"

# How a component's weights are stored. Every transformer and text encoder goes through the
# runtime's own loader (safetensors header -> block layout -> device), whether the file holds
# plain bf16 tensors or comfy-kitchen quantized ones; ``diffusers`` marks the small companions
# (VAE, tokenizer, scheduler) that load through their libraries.
FORMAT_DIFFUSERS = "diffusers"
FORMAT_SAFETENSORS = "safetensors"
FORMAT_COMFY = "comfy"
QUANT_INT8 = "int8_convrot"
QUANT_W4A8 = "w4a8_gptq"

TRANSFORMER_DEPTH = 42
ASPECT_RATIOS = ("1:1", "4:3", "3:4", "3:2", "2:3", "16:9", "9:16", "21:9", "9:21")
RESOLUTION_TIERS = ("1M", "1.5M", "2M")
DEFAULT_RESOLUTION_TIER = "1M"
CANVAS_MULTIPLE = 16
MIN_CANVAS_PIXELS = 512 * 512
MAX_CANVAS_PIXELS = 2048 * 2048
DEFAULT_STEPS = 50
DEFAULT_GUIDANCE_SCALE = 3.0
DEFAULT_UNCOND_SKIP_LAYERS = (22,)
MAX_SEQUENCE_LENGTH = 4096

# Plan levels of a component that only runs whole.
WHOLE_PLANS = PLAN_LEVELS[:2]
# How each unit competes for the device (``memory_plan`` demands); ``generator`` is the text encoder loaded
# with its vocabulary head as the prompt enhancer.
UNIT_DEMANDS = {
    "text_encoder": DEMAND_YIELD, "generator": DEMAND_WHOLE, "transformer": DEMAND_CLAIM, "vae": DEMAND_WHOLE,
}
# Activation estimates: device memory a phase reserves beyond its weights, allocator slack included, profiled on
# a 24 GB RTX 3090 Ti. The vocabulary head costs 2.2 GiB per token step.
TRANSFORMER_ACTIVATION = {"activation_per_pixel": 800}
TEXT_ENCODER_ACTIVATION = {"activation_mib": 1024}
GENERATOR_ACTIVATION = {"activation_mib": 3072}
# The VAE decodes in float32; ``tile_sides`` is what it falls back to, largest first, when a canvas does not fit.
VAE_ACTIVATION = {"activation_per_pixel": 6000, "tile_sides": (1024, 512, 256)}
DEFAULT_CANVAS_PIXELS = 1024 * 1024
# Loaded sizes in MiB as ``scripts/validate_memory_manifest.py --print`` reports them. Text encoder precisions:
# (trunk, trunk with the vocabulary head, layers, largest layer, all layers).
TRANSFORMER_MEMORY = {"bf16": (622, 42, 217, 9073), "int8": (622, 42, 109, 4542)}
TEXT_ENCODER_MEMORY = {
    "bf16": (2810, 4750, 32, 417, 13199), "int8": (2419, 3390, 32, 209, 6612), "w4a8": (2810, 3781, 32, 118, 3728),
}


def shard_files(prefix: str, total: int) -> tuple[str, ...]:
    return tuple(f"{prefix}-{index:05d}-of-{total:05d}.safetensors" for index in range(1, total + 1))


def source(repo: str, revision: str, subfolder: str, files: tuple[str, ...]) -> dict[str, Any]:
    return {"repo": repo, "revision": revision, "subfolder": subfolder, "files": files}


TRANSFORMER_SHARDS = shard_files("diffusion_pytorch_model", 3)
TRANSFORMER_FILES = ("config.json", "diffusion_pytorch_model.safetensors.index.json", *TRANSFORMER_SHARDS)
TEXT_ENCODER_CONFIG_FILES = ("config.json",)
HERETIC_SHARDS = tuple(f"model.safetensors-{index:05d}-of-00004.safetensors" for index in range(1, 5))
HERETIC_FILES = ("config.json", "model.safetensors.index.json", "heretic_merge_info.json", *HERETIC_SHARDS)
HERETIC_INT8_FILE = "moss_te_heretic_full_int8_convrot.safetensors"
COMFY_TEXT_ENCODER_FILES = {
    "bf16": "qwen3.5_9b_bf16.safetensors",
    "int8": "qwen3.5_9b_int8_convrot.safetensors",
    "w4a8": "qwen3.5_9b_w4a8_gptq.safetensors",
}
COMFY_TRANSFORMER_FILES = {
    WORKFLOW_BASE: "moss_image_base_int8_convrot.safetensors",
    WORKFLOW_SFT: "moss_image_sft_int8_convrot.safetensors",
}
TOKENIZER_FILES = ("chat_template.jinja", "tokenizer.json", "tokenizer_config.json")
VAE_FILES = ("config.json", "diffusion_pytorch_model.safetensors")
SCHEDULER_FILES = ("scheduler_config.json",)


def _transformer_components(workflow: str, repo: str, revision: str) -> dict[str, dict[str, Any]]:
    common = {"kind": "transformer", "workflow": workflow, "license": APACHE_LICENSE, "memory_plans": PLAN_LEVELS}
    comfy_file = COMFY_TRANSFORMER_FILES[workflow]
    return {
        f"transformer-{workflow}-bf16": {
            **common, "precision": "bf16", "format": FORMAT_SAFETENSORS, "size_gb": 10.2,
            "memory": stack_memory(*TRANSFORMER_MEMORY["bf16"], **TRANSFORMER_ACTIVATION),
            "sources": (source(repo, revision, "transformer", TRANSFORMER_FILES),),
        },
        f"transformer-{workflow}-int8": {
            **common, "precision": "int8", "format": FORMAT_COMFY, "quantization": QUANT_INT8, "size_gb": 5.4,
            "memory": stack_memory(*TRANSFORMER_MEMORY["int8"], **TRANSFORMER_ACTIVATION),
            "sources": (
                source(COMFY_REPO, COMFY_REVISION, "diffusion_models", (comfy_file,)),
                source(repo, revision, "transformer", ("config.json",)),
            ),
        },
    }


def _text_encoder_memory(precision: str) -> dict[str, Any]:
    trunk, generator_trunk, *stack = TEXT_ENCODER_MEMORY[precision]
    return {
        "memory_plans": PLAN_LEVELS, "memory": stack_memory(trunk, *stack, **TEXT_ENCODER_ACTIVATION),
        # As the prompt enhancer the same file generates token by token, which only runs on a whole model.
        "roles": {"generator": {
            "memory_plans": WHOLE_PLANS, "memory": stack_memory(generator_trunk, *stack, **GENERATOR_ACTIVATION),
        }},
    }


def _comfy_text_encoder(precision: str, fmt: str, size_gb: float, quantization: str | None) -> dict[str, Any]:
    filename = COMFY_TEXT_ENCODER_FILES[precision]
    spec: dict[str, Any] = {
        "kind": "text_encoder", "variant": TEXT_ENCODER_OFFICIAL, "precision": precision, "format": fmt,
        "size_gb": size_gb, "license": APACHE_LICENSE, **_text_encoder_memory(precision),
        "sources": (
            source(COMFY_REPO, COMFY_REVISION, "text_encoders", (filename,)),
            source(BASE_REPO, BASE_REVISION, "text_encoder", TEXT_ENCODER_CONFIG_FILES),
        ),
    }
    if quantization is not None:
        spec["quantization"] = quantization
    return spec


# Every component is published; a component is complete when all declared files exist.
COMPONENTS: dict[str, dict[str, Any]] = {
    **_transformer_components(WORKFLOW_BASE, BASE_REPO, BASE_REVISION),
    **_transformer_components(WORKFLOW_SFT, SFT_REPO, SFT_REVISION),
    # Comfy-Org ships the complete Qwen3.5-9B (with lm_head), so one file serves the
    # text encoder and the prompt enhancer.
    "text_encoder-qwen3.5-9b-bf16": _comfy_text_encoder("bf16", FORMAT_SAFETENSORS, 19.3, None),
    "text_encoder-qwen3.5-9b-int8": _comfy_text_encoder("int8", FORMAT_COMFY, 9.7, QUANT_INT8),
    "text_encoder-qwen3.5-9b-w4a8": _comfy_text_encoder("w4a8", FORMAT_COMFY, 7.3, QUANT_W4A8),
    "text_encoder-heretic-bf16": {
        "kind": "text_encoder", "variant": TEXT_ENCODER_HERETIC, "precision": "bf16",
        "format": FORMAT_SAFETENSORS, "size_gb": 19.3, "license": APACHE_LICENSE,
        **_text_encoder_memory("bf16"),
        "sources": (source(HERETIC_REPO, HERETIC_REVISION, "", HERETIC_FILES),),
    },
    "text_encoder-heretic-int8": {
        "kind": "text_encoder", "variant": TEXT_ENCODER_HERETIC, "precision": "int8",
        "format": FORMAT_COMFY, "quantization": QUANT_INT8, "size_gb": 9.7, "license": APACHE_LICENSE,
        **_text_encoder_memory("int8"),
        "sources": (
            source(HERETIC_REPO, HERETIC_REVISION, "int8", (HERETIC_INT8_FILE,)),
            source(HERETIC_REPO, HERETIC_REVISION, "", ("config.json", "heretic_merge_info.json")),
        ),
    },
    # Text-encoder config, tokenizer, VAE and scheduler come from the Base repo (the SFT repo
    # ships byte-identical copies; verified 2026-11-13).
    "tokenizer": {
        "kind": "tokenizer", "format": FORMAT_DIFFUSERS, "license": APACHE_LICENSE,
        "sources": (source(BASE_REPO, BASE_REVISION, "tokenizer", TOKENIZER_FILES),),
    },
    "vae": {
        "kind": "vae", "format": FORMAT_SAFETENSORS, "size_gb": 0.25, "license": APACHE_LICENSE,
        "memory_plans": WHOLE_PLANS, "memory": {"mib": 238, **VAE_ACTIVATION},
        "sources": (source(BASE_REPO, BASE_REVISION, "vae", VAE_FILES),),
    },
    "scheduler": {
        "kind": "scheduler", "format": FORMAT_DIFFUSERS, "license": APACHE_LICENSE,
        "sources": (source(BASE_REPO, BASE_REVISION, "scheduler", SCHEDULER_FILES),),
    },
}

SHARED_COMPONENTS = ("tokenizer", "vae", "scheduler")
# Component option rows, in order of preference (``modoforge_runtime_protocol.components``). INT8 leads:
# its kernels are native from Ampere on.
TRANSFORMER_CHOICES = {
    WORKFLOW_BASE: (("int8", ("transformer-base-int8",)), ("bf16", ("transformer-base-bf16",))),
    WORKFLOW_SFT: (("int8", ("transformer-sft-int8",)), ("bf16", ("transformer-sft-bf16",))),
}
# The Heretic text encoder is published as bf16 and INT8 ConvRot only.
TEXT_ENCODER_CHOICES = (
    (TEXT_ENCODER_OFFICIAL, "int8", ("text_encoder-qwen3.5-9b-int8",)),
    (TEXT_ENCODER_OFFICIAL, "bf16", ("text_encoder-qwen3.5-9b-bf16",)),
    (TEXT_ENCODER_OFFICIAL, "w4a8", ("text_encoder-qwen3.5-9b-w4a8",)),
    (TEXT_ENCODER_HERETIC, "int8", ("text_encoder-heretic-int8",)),
    (TEXT_ENCODER_HERETIC, "bf16", ("text_encoder-heretic-bf16",)),
)

CAPABILITIES = ("text_to_image", "layout_prompt", "negative_prompt", "skip_layer_guidance", "style_lora")
SUPPORTED_MODES = ("text_to_image",)


def text_encoder_declaration(component_id: str, prompt_enhancer: str) -> dict[str, Any]:
    """The text encoder's ledger entry: its ``generator`` role when it doubles as the prompt enhancer."""
    spec = COMPONENTS[component_id]
    return spec["roles"]["generator"] if prompt_enhancer == "on" else spec


def request_activations(components: Mapping[str, str], *, pixels: int, frame_pixels: int, prompt_enhancer: str) -> dict[str, int]:
    """Activation estimate, in bytes, of each unit (the selected ``components`` by role) for one request.

    ``frame_pixels`` is what the VAE decodes at a time: a tile when the canvas does not fit the device.
    """
    encoding = text_encoder_declaration(components["text_encoder"], prompt_enhancer)["memory"]
    return {
        "text_encoder": encoding["activation_mib"] * MIB,
        "transformer": COMPONENTS[components["transformer"]]["memory"]["activation_per_pixel"] * pixels,
        "vae": COMPONENTS[components["vae"]]["memory"]["activation_per_pixel"] * frame_pixels,
    }


def declared_units(components: Mapping[str, str], prompt_enhancer: str = "off", *, tiled: bool = True) -> list[Unit]:
    """Units of a default request as the manifest declares them, in pipeline order.

    ``tiled`` counts the VAE at its smallest tile, the least the components need; otherwise it decodes the canvas whole.
    """
    vae = COMPONENTS[components["vae"]]
    side = min(vae["memory"]["tile_sides"])
    activations = request_activations(
        components, pixels=DEFAULT_CANVAS_PIXELS, frame_pixels=side * side if tiled else DEFAULT_CANVAS_PIXELS,
        prompt_enhancer=prompt_enhancer,
    )
    text_encoder = "generator" if prompt_enhancer == "on" else "text_encoder"
    return [
        declared_unit(
            "text_encoder", UNIT_DEMANDS[text_encoder],
            text_encoder_declaration(components["text_encoder"], prompt_enhancer), activations["text_encoder"],
        ),
        declared_unit(
            "transformer", UNIT_DEMANDS["transformer"], COMPONENTS[components["transformer"]], activations["transformer"],
        ),
        declared_unit("vae", UNIT_DEMANDS["vae"], vae, activations["vae"]),
    ]


def model_entry(*, model_id: str, workflow: str) -> dict[str, object]:
    repo, revision = (BASE_REPO, BASE_REVISION) if workflow == WORKFLOW_BASE else (SFT_REPO, SFT_REVISION)
    spec: dict[str, object] = {
        "id": model_id,
        "status": "implemented",
        "workflow": workflow,
        "distilled": False,
        "components": SHARED_COMPONENTS,
        "component_options": {
            "transformer": {"parameters": ("model_precision",), "choices": TRANSFORMER_CHOICES[workflow]},
            "text_encoder": {"parameters": ("text_encoder", "text_encoder_precision"), "choices": TEXT_ENCODER_CHOICES},
        },
        "source": f"https://huggingface.co/{repo}/tree/{revision}",
        "license": APACHE_LICENSE,
        "license_source": LICENSE_SOURCE,
        "commercial_use": True,
        "capabilities": CAPABILITIES,
        "supported_modes": SUPPORTED_MODES,
        "default_steps": DEFAULT_STEPS,
        "default_guidance_scale": DEFAULT_GUIDANCE_SCALE,
        "canvas_multiple": CANVAS_MULTIPLE,
        "default_resolution_tier": DEFAULT_RESOLUTION_TIER,
    }
    components = component_roles(COMPONENTS, resolve_components(spec, {})[1])
    # For the default component options, enhancer off: MiB each plan level needs for a default request, and the download.
    spec["memory_plans"] = PLAN_LEVELS
    spec["memory"] = plan_requirements(declared_units(components), declared_units(components, tiled=False))
    spec["download_gb"] = round(sum(float(COMPONENTS[name].get("size_gb", 0)) for name in components.values()), 1)
    return spec


SUPPORTED_MODELS = (
    model_entry(model_id="moss-image-base", workflow=WORKFLOW_BASE),
    model_entry(model_id="moss-image-sft", workflow=WORKFLOW_SFT),
)
SUPPORTED_MODEL_IDS = tuple(str(item["id"]) for item in SUPPORTED_MODELS)
DEFAULT_MODEL = "moss-image-sft"
MODELS_BY_ID = {str(item["id"]): item for item in SUPPORTED_MODELS}
SUPPORTED_COMPONENTS = tuple({"id": name, **spec} for name, spec in COMPONENTS.items())
COMPONENT_OPTION_KEYS = option_keys(SUPPORTED_MODELS)

LORA_CATEGORIES = ("style", "character", "concept", "effect")
COMPOSABLE_STACK_LIMIT = 4
LORAS: tuple[LoraRecord, ...] = (
    LoraRecord(
        id="nsfw-uncensored",
        display_name="MOSS-Image NSFW Uncensored",
        role="composable",
        category="concept",
        workflows=(WORKFLOW_SFT, WORKFLOW_BASE),
        source=LoraSource(
            repo=NSFW_LORA_REPO, revision=NSFW_LORA_REVISION, filename="pytorch_lora_weights.safetensors",
            sha256="79b9c653f58453f84a44f2be67aa45f4f998618b0af5d84a5b9066e8c5666ba3", size=74377208,
        ),
        trigger_words=("moss_xvstyle",),
        default_scale=0.8,
        scale_range=(0.7, 0.9),
        license=APACHE_LICENSE,
        tags=("adult", "uncensored"),
        notes=(
            "PEFT rank-16 adapter on every DiT block projection (q/k/v/o/ffn_up_gate/ffn_down); "
            "trained on MOSS-Image-Base, recommended on SFT. Opt-in: never pulled automatically."
        ),
    ),
)

SERVER = {
    "protocol": "image-generation-v1",
    "supports_sessions": False,
    "supports_generation_cancellation": True,
    "default_concurrency": 1,
    "transport_scope": "local-filesystem",
}
FEATURES = {
    "supports_negative_prompt": True,
    "supports_guidance_scale": True,
    "supports_inference_steps": True,
    "supports_seed": True,
    "supports_lora": True,
    "supports_reference_images": False,
    "supports_transparent_background": False,
    "supports_editing": False,
    "supports_batch_editing": False,
    "supports_edit_mask": False,
    "supports_edit_bbox": False,
    "supports_layout_prompt": True,
    "supports_skip_layer_guidance": True,
    "supports_prompt_enhancer": True,
    "supports_callback": False,
    "supports_batch_submit": False,
    "supported_modes": SUPPORTED_MODES,
    "supported_aspect_ratios": ASPECT_RATIOS,
    "supported_resolution_tiers": RESOLUTION_TIERS,
    "canvas_multiple": CANVAS_MULTIPLE,
    "min_canvas_pixels": MIN_CANVAS_PIXELS,
    "max_canvas_pixels": MAX_CANVAS_PIXELS,
    "max_edit_input_images": 0,
    "composable_lora_limit": COMPOSABLE_STACK_LIMIT,
    "distilled_models_fix_sampler": False,
}

PROVIDERS = (
    {
        "kind": KIND,
        "provider": PROVIDER,
        "default_model": DEFAULT_MODEL,
        "sampler": {
            "kind": "flow-match-euler", "default_steps": DEFAULT_STEPS, "shift": 5.0,
            "default_guidance_scale": DEFAULT_GUIDANCE_SCALE,
            "default_uncond_skip_layers": DEFAULT_UNCOND_SKIP_LAYERS,
            "transformer_depth": TRANSFORMER_DEPTH,
            "max_sequence_length": MAX_SEQUENCE_LENGTH,
            "prompt_enhancer": "selected text encoder",
        },
        "features": FEATURES,
        "server": SERVER,
        "supported_models": SUPPORTED_MODELS,
        "supported_components": SUPPORTED_COMPONENTS,
    },
)


def component_catalog(root: Path) -> ComponentCatalog:
    """The declared components and models with their files under one models root."""
    return ComponentCatalog(root=root, components=COMPONENTS, models=MODELS_BY_ID)


def loras_dir(root: Path) -> Path:
    return root / LORAS_DIRNAME


def model_scan_rules(root: Path) -> dict[tuple[str, str], ModelScanRule]:
    return {(KIND, PROVIDER): component_catalog(root).scan_rule()}


__all__ = [
    "APACHE_LICENSE", "ASPECT_RATIOS", "BASE_REPO", "BASE_REVISION", "CANVAS_MULTIPLE",
    "COMFY_REPO", "COMFY_REVISION", "COMPONENTS", "COMPONENT_OPTION_KEYS", "COMPOSABLE_STACK_LIMIT",
    "DEFAULT_CANVAS_PIXELS", "DEFAULT_GUIDANCE_SCALE",
    "DEFAULT_MODEL", "DEFAULT_RESOLUTION_TIER", "DEFAULT_STEPS", "DEFAULT_UNCOND_SKIP_LAYERS",
    "FEATURES", "FORMAT_COMFY", "FORMAT_DIFFUSERS", "FORMAT_SAFETENSORS",
    "HERETIC_REPO", "HERETIC_REVISION", "KIND", "LORAS", "LORA_CATEGORIES", "MAX_CANVAS_PIXELS",
    "MAX_SEQUENCE_LENGTH", "MIN_CANVAS_PIXELS", "MODELS_BY_ID", "NSFW_LORA_REPO", "NSFW_LORA_REVISION",
    "PROVIDER", "PROVIDERS", "PROVIDER_NAMES", "QUANT_INT8", "QUANT_W4A8",
    "RESOLUTION_TIERS", "SFT_REPO", "SFT_REVISION", "SHARED_COMPONENTS", "SUPPORTED_COMPONENTS",
    "SUPPORTED_MODELS", "SUPPORTED_MODEL_IDS", "TEXT_ENCODER_CHOICES", "TEXT_ENCODER_HERETIC", "TEXT_ENCODER_OFFICIAL",
    "TRANSFORMER_CHOICES", "TRANSFORMER_DEPTH", "UNIT_DEMANDS", "WHOLE_PLANS", "WORKFLOWS", "WORKFLOW_BASE",
    "WORKFLOW_SFT", "component_catalog", "declared_units",
    "loras_dir", "model_scan_rules", "request_activations",
    "shard_files", "source", "text_encoder_declaration",
]

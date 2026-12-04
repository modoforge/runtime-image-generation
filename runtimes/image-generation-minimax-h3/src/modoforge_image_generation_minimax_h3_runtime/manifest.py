"""Provider, model, weight-component, LoRA catalogue and model-scan declarations for MiniMax-H3-Image.

One provider serves both models: the official network and Comfy-Org's pruned one. The checkpoint is
distilled twice over: guidance is in the weights and sampling runs a fixed six-step grid with one
output head per step, so no model takes a negative prompt, a guidance scale or a step count. A model
is assembled from components: its ``component_options`` map the weight options to the transformer
and conditioner files they select.

The official transformer is MiniMaxAI's diffusers shards; the pruned ones are Comfy-Org's single-file
checkpoints in ComfyUI's ``comfy_quant`` layout (AdaLN curve form, comfy-kitchen kernels).
The Qwen3-VL-32B conditioner, its tokenizer and its processor are the files MiniMax-H3 (video)
publishes, byte for byte, and are declared from the pins the video runtime uses.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from modoforge_runtime_common.components import ComponentCatalog, component_roles
from modoforge_runtime_common.lora import LoraRecord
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
PROVIDER = "minimax-h3-image"
PROVIDER_NAMES = (PROVIDER,)

# One checkpoint family serves text-to-image and editing; LoRAs are registered against it.
WORKFLOW_IMAGE = "image"
WORKFLOWS = (WORKFLOW_IMAGE,)

BASE_REPO = "MiniMaxAI/MiniMax-H3-Image"
BASE_REVISION = "5f90473023975e6271b0ed1dd84c4e88e4bbc6d3"
BASE_LICENSE = "MiniMax-H3-Image-Community-License"
BASE_LICENSE_SOURCE = f"https://huggingface.co/{BASE_REPO}/blob/{BASE_REVISION}/LICENSE"
# Comfy-Org's redistribution: the pruned (AdaLN curve) transformer in bf16 / INT8 ConvRot / W4A8.
COMFY_REPO = "Comfy-Org/MiniMax-H3-Image"
COMFY_REVISION = "0bb149f51e3156ed4b90dd45d5620346bfe1df8f"
# The conditioner as the MiniMax-H3 video runtime pins it: official bf16 shards, tokenizer and
# processor, and Comfy-Org's quantized cuts at decoder layer 50.
CONDITIONER_REPO = "MiniMaxAI/MiniMax-H3"
CONDITIONER_REVISION = "42ed227ee7df40d41602854ae760620d6eb651fe"
CONDITIONER_LICENSE = "MiniMax-H3-Community-License"
COMFY_CONDITIONER_REPO = "Comfy-Org/MiniMax-H3"
COMFY_CONDITIONER_REVISION = "54472221d27c695fca9621b0c3ed52f06c4af707"
# Model domain of the video runtime; a pull links the conditioner files it already holds.
VIDEO_RUNTIME_DOMAIN = "video_generation_minimax_h3"

LORAS_DIRNAME = "loras"

FORMAT_DIFFUSERS = "diffusers"
FORMAT_COMFY = "comfy"
QUANT_INT8 = "int8_convrot"
QUANT_W4A8 = "w4a8"
QUANT_NVFP4_AWQ = "nvfp4_awq"
# Comfy-Org's AdaLN curve: rank 8 over 1025 grid rows, read from the checkpoint at load time.
COMFY_ADALN_CURVE = {"rank": 8, "grid": 1025}

ASPECT_RATIOS = ("1:1", "4:3", "3:4", "3:2", "2:3", "16:9", "9:16", "21:9", "9:21")
RESOLUTION_TIERS = ("2K", "4K")
DEFAULT_RESOLUTION_TIER = "2K"
CANVAS_MULTIPLE = 32
MAX_REFERENCE_IMAGES = 16
# Sampling steps the checkpoint is distilled to, each with its own output head.
PDD_STEPS = 6
# The pipeline generates a smaller request on a canvas of this area and resizes the result back.
MIN_GENERATION_PIXELS = 2048 * 2048
# The model's working range ends at about 20 megapixels.
MAX_CANVAS_PIXELS = 20 * 1024 * 1024
# Short-edge bounds the pipeline resizes a reference image into: for the VAE, for the conditioner.
REFERENCE_SHORT_EDGE = (1024, 2048)
VISION_SHORT_EDGE = (1024, 1024)

# Plan levels of a component that only runs whole.
WHOLE_PLANS = PLAN_LEVELS[:2]
# How each unit competes for the device (``memory_plan`` demands).
UNIT_DEMANDS = {"text_encoder": DEMAND_YIELD, "transformer": DEMAND_CLAIM, "vae": DEMAND_WHOLE}
# Activation estimates: device memory a phase reserves beyond its weights, allocator slack included,
# profiled on a 24 GB RTX 3090 Ti. Denoising scales with the rows of the packed sequence, the canvas
# and every reference image at the size the pipeline keeps it: it grew 200-230 B per pixel for
# text-to-image at 2K and 4K and 230-330 B per pixel with references, across the transformer precisions.
# Its fixed share is what the allocator cannot hand it once the conditioner gave room block by block:
# an NVFP4 conditioner left 0.8 GiB of the device in fragments, and adapters add their own temporaries.
# ``vision_per_pixel`` is what the conditioner spends reading a reference (1150 B per pixel). The VAE
# always works in 256-pixel tiles, so its own growth is small (60 B per decoded pixel, 140 B per
# encoded reference pixel); its fixed share is the slack the allocator needs to place it after the
# transformer ran.
TRANSFORMER_ACTIVATION = {"activation_mib": 1024, "activation_per_pixel": 300}
TEXT_ENCODER_ACTIVATION = {"activation_mib": 1024, "vision_per_pixel": 1300}
VAE_ACTIVATION = {"activation_mib": 1024, "activation_per_pixel": 64, "reference_per_pixel": 140}
# The request each model's requirements are derived for and a server is admitted on: text-to-image at 2K.
DEFAULT_CANVAS_PIXELS = 2048 * 2048
# Loaded sizes in MiB as ``scripts/validate_memory_manifest.py --print`` reports them:
# (trunk, blocks, largest block, all blocks). Transformers by (pruned, precision), conditioners by precision.
TRANSFORMER_MEMORY = {
    (False, "bf16"): (1652, 50, 1232, 61567), (True, "bf16"): (1537, 50, 737, 36835),
    (True, "int8"): (1537, 50, 370, 18471), (True, "w4a8"): (1537, 50, 209, 10432),
}
TEXT_ENCODER_MEMORY = {
    "bf16": (2620, 50, 931, 46502), "int8": (2620, 50, 466, 23265), "nvfp4": (2620, 50, 262, 13083),
}


def shard_files(prefix: str, total: int) -> tuple[str, ...]:
    return tuple(f"{prefix}-{index:05d}-of-{total:05d}.safetensors" for index in range(1, total + 1))


def source(repo: str, revision: str, subfolder: str, files: tuple[str, ...]) -> dict[str, Any]:
    return {"repo": repo, "revision": revision, "subfolder": subfolder, "files": files}


def transformer_memory(pruned: bool, precision: str) -> dict[str, Any]:
    sizes = TRANSFORMER_MEMORY[pruned, precision]
    return {"memory_plans": PLAN_LEVELS, "memory": stack_memory(*sizes, **TRANSFORMER_ACTIVATION)}


def text_encoder_memory(precision: str) -> dict[str, Any]:
    sizes = TEXT_ENCODER_MEMORY[precision]
    return {"memory_plans": PLAN_LEVELS, "memory": stack_memory(*sizes, **TEXT_ENCODER_ACTIVATION)}


def comfy_transformer(precision: str, filename: str, size_gb: float, quantization: str | None) -> dict[str, Any]:
    """A ComfyUI-layout pruned DiT: one safetensors file that also declares its AdaLN curve."""
    spec: dict[str, Any] = {
        "kind": "transformer", "pruned": True, "precision": precision, "format": FORMAT_COMFY,
        "size_gb": size_gb, "license": BASE_LICENSE, **transformer_memory(True, precision),
        "sources": (source(COMFY_REPO, COMFY_REVISION, "diffusion_models", (filename,)),),
    }
    if quantization is not None:
        spec["quantization"] = quantization
    return spec


def comfy_text_encoder(precision: str, filename: str, size_gb: float, quantization: str) -> dict[str, Any]:
    """A ComfyUI-layout conditioner cut at decoder layer 50, rebuilt from ``text_encoder-config``."""
    return {
        "kind": "text_encoder", "precision": precision, "format": FORMAT_COMFY, "quantization": quantization,
        "size_gb": size_gb, "license": CONDITIONER_LICENSE, **text_encoder_memory(precision),
        "sources": (source(COMFY_CONDITIONER_REPO, COMFY_CONDITIONER_REVISION, "text_encoders", (filename,)),),
    }


TRANSFORMER_FILES = (
    "config.json", "diffusion_pytorch_model.safetensors.index.json",
    *shard_files("diffusion_pytorch_model", 12),
)
TEXT_ENCODER_FILES = (
    "config.json", "model.safetensors.index.json",
    *shard_files("model", 14),
)
TEXT_ENCODER_CONFIG_FILES = ("config.json",)
VAE_FILES = ("config.json", "diffusion_pytorch_model.safetensors")
TOKENIZER_FILES = ("tokenizer_config.json", "tokenizer.json", "vocab.json", "merges.txt")
PROCESSOR_FILES = (
    "preprocessor_config.json", "video_preprocessor_config.json", "chat_template.json",
    "tokenizer_config.json", "tokenizer.json", "vocab.json", "merges.txt",
)
SCHEDULER_FILES = ("scheduler_config.json",)
PIPELINE_INDEX_FILES = ("modular_model_index.json",)

# Every component lists its files explicitly; a component is complete when all of them are present.
COMPONENTS: dict[str, dict[str, Any]] = {
    "transformer-bf16": {
        "kind": "transformer", "pruned": False, "precision": "bf16", "format": FORMAT_DIFFUSERS,
        "size_gb": 66.3, "license": BASE_LICENSE, **transformer_memory(False, "bf16"),
        "sources": (source(BASE_REPO, BASE_REVISION, "transformer_diffusers", TRANSFORMER_FILES),),
    },
    "transformer-comfy-bf16": comfy_transformer(
        "bf16", "minimax_h3_image_pruned_bf16.safetensors", 40.2, None,
    ),
    "transformer-comfy-int8": comfy_transformer(
        "int8", "minimax_h3_image_pruned_int8_convrot.safetensors", 21.0, QUANT_INT8,
    ),
    "transformer-comfy-w4a8": comfy_transformer(
        "w4a8", "minimax_h3_image_pruned_w4a8.safetensors", 12.5, QUANT_W4A8,
    ),
    # Official bf16 conditioner (Qwen3-VL-32B, 64 layers). The loader reads only layers 0-49, the
    # embeddings and the vision tower (MiniMax-H3-Image taps ``hidden_states[50]``).
    "text_encoder-bf16": {
        "kind": "text_encoder", "precision": "bf16", "format": FORMAT_DIFFUSERS,
        "size_gb": 66.7, "license": CONDITIONER_LICENSE, **text_encoder_memory("bf16"),
        "sources": (source(CONDITIONER_REPO, CONDITIONER_REVISION, "text_encoder", TEXT_ENCODER_FILES),),
    },
    "text_encoder-comfy-int8": comfy_text_encoder(
        "int8", "qwen3vl_32b_minimax_h3_int8_convrot.safetensors", 27.1, QUANT_INT8,
    ),
    # AWQ-calibrated NVFP4 flagged weight-only by Comfy-Org: dequantized inside every matmul, so any GPU runs it.
    "text_encoder-comfy-nvfp4": comfy_text_encoder(
        "nvfp4", "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors", 15.7, QUANT_NVFP4_AWQ,
    ),
    # Qwen3-VL architecture config every conditioner checkpoint is rebuilt from (shared by both models).
    "text_encoder-config": {
        "kind": "text_encoder_config", "format": FORMAT_DIFFUSERS, "license": CONDITIONER_LICENSE,
        "sources": (source(CONDITIONER_REPO, CONDITIONER_REVISION, "text_encoder", TEXT_ENCODER_CONFIG_FILES),),
    },
    "vae": {
        "kind": "vae", "format": FORMAT_DIFFUSERS, "size_gb": 2.3, "license": BASE_LICENSE,
        "memory_plans": WHOLE_PLANS, "memory": {"mib": 1459, **VAE_ACTIVATION},
        "sources": (source(BASE_REPO, BASE_REVISION, "vae_diffusers", VAE_FILES),),
    },
    "tokenizer": {
        "kind": "tokenizer", "format": FORMAT_DIFFUSERS, "license": CONDITIONER_LICENSE,
        "sources": (source(CONDITIONER_REPO, CONDITIONER_REVISION, "tokenizer", TOKENIZER_FILES),),
    },
    "processor": {
        "kind": "processor", "format": FORMAT_DIFFUSERS, "license": CONDITIONER_LICENSE,
        "sources": (source(CONDITIONER_REPO, CONDITIONER_REVISION, "processor", PROCESSOR_FILES),),
    },
    "scheduler": {
        "kind": "scheduler", "format": FORMAT_DIFFUSERS, "license": BASE_LICENSE,
        "sources": (source(BASE_REPO, BASE_REVISION, "scheduler", SCHEDULER_FILES),),
    },
    "pipeline-index": {
        "kind": "pipeline_index", "format": FORMAT_DIFFUSERS, "license": BASE_LICENSE,
        "sources": (source(BASE_REPO, BASE_REVISION, "", PIPELINE_INDEX_FILES),),
    },
}

# Components both models use beside their transformer and conditioner.
SHARED_COMPONENTS = ("vae", "tokenizer", "processor", "scheduler", "pipeline-index", "text_encoder-config")
# Component option rows by whether the network is pruned, in order of preference
# (``modoforge_runtime_protocol.components``). W4A8 leads the pruned ones: the smallest file, native from Ampere on.
TRANSFORMER_CHOICES = {
    False: (("bf16", ("transformer-bf16",)),),
    True: (
        ("w4a8", ("transformer-comfy-w4a8",)), ("int8", ("transformer-comfy-int8",)),
        ("bf16", ("transformer-comfy-bf16",)),
    ),
}
# The official network is the reference, so its conditioner defaults to the official shards as well.
TEXT_ENCODER_CHOICES = {
    False: (
        ("bf16", ("text_encoder-bf16",)), ("int8", ("text_encoder-comfy-int8",)),
        ("nvfp4", ("text_encoder-comfy-nvfp4",)),
    ),
    True: (
        ("int8", ("text_encoder-comfy-int8",)), ("bf16", ("text_encoder-bf16",)),
        ("nvfp4", ("text_encoder-comfy-nvfp4",)),
    ),
}
# Components the video runtime's model domain holds under the same ids and pins.
VIDEO_RUNTIME_COMPONENTS = (
    "text_encoder-bf16", "text_encoder-comfy-int8", "text_encoder-comfy-nvfp4", "text_encoder-config",
    "tokenizer", "processor",
)

CAPABILITIES = ("text_to_image", "image_editing", "multi_reference_editing", "style_lora")
SUPPORTED_MODES = ("text_to_image", "image_edit")
# What the community license attaches to commercial use; the license text is authoritative.
COMMERCIAL_USE_CONDITIONS = (
    "not licensed in the European Union, the United Kingdom, South Korea and the United States",
    "annual revenue above USD 1 million, or offering the model as a hosted service, needs MiniMax's prior written authorization",
    "commercial products display \"MiniMax-H3-Image\" in their user interface",
)


def request_activations(
    components: Mapping[str, str], *, pixels: int, reference_pixels: Sequence[int] = (), vision_pixels: Sequence[int] = (),
) -> dict[str, int]:
    """Activation estimate, in bytes, of each pipeline unit (the selected ``components`` by role) for one request.

    ``pixels`` is the canvas the pipeline denoises; ``reference_pixels`` and ``vision_pixels``
    are the reference images as it resizes them for the VAE and for the conditioner.
    """
    transformer, text_encoder, vae = (
        COMPONENTS[components[role]]["memory"] for role in ("transformer", "text_encoder", "vae")
    )
    decode = vae["activation_per_pixel"] * pixels
    encode = vae["reference_per_pixel"] * max(reference_pixels, default=0)
    denoise = transformer["activation_per_pixel"] * (pixels + sum(reference_pixels))
    return {
        "text_encoder": text_encoder["activation_mib"] * MIB + text_encoder["vision_per_pixel"] * sum(vision_pixels),
        "transformer": transformer["activation_mib"] * MIB + denoise,
        "vae": vae["activation_mib"] * MIB + max(decode, encode),
    }


def declared_units(components: Mapping[str, str]) -> list[Unit]:
    """Units of a default text-to-image request as the manifest declares them, in pipeline order."""
    activations = request_activations(components, pixels=DEFAULT_CANVAS_PIXELS)
    return [
        declared_unit(role, UNIT_DEMANDS[role], COMPONENTS[components[role]], activations[role])
        for role in ("text_encoder", "transformer", "vae")
    ]


def model_entry(*, model_id: str, pruned: bool) -> dict[str, object]:
    spec: dict[str, object] = {
        "id": model_id,
        "status": "implemented",
        "workflow": WORKFLOW_IMAGE,
        "distilled": True,
        "pruned": pruned,
        "components": SHARED_COMPONENTS,
        "component_options": {
            "transformer": {"parameters": ("model_precision",), "choices": TRANSFORMER_CHOICES[pruned]},
            "text_encoder": {"parameters": ("text_encoder_precision",), "choices": TEXT_ENCODER_CHOICES[pruned]},
        },
        "adaln_curve": COMFY_ADALN_CURVE if pruned else None,
        "source": f"https://huggingface.co/{BASE_REPO}/tree/{BASE_REVISION}",
        "license": BASE_LICENSE,
        "license_source": BASE_LICENSE_SOURCE,
        "commercial_use": True,
        "commercial_use_conditions": COMMERCIAL_USE_CONDITIONS,
        "capabilities": CAPABILITIES,
        "supported_modes": SUPPORTED_MODES,
        "default_steps": PDD_STEPS,
        "canvas_multiple": CANVAS_MULTIPLE,
        "default_resolution_tier": DEFAULT_RESOLUTION_TIER,
        "max_reference_images": MAX_REFERENCE_IMAGES,
    }
    components = component_roles(COMPONENTS, resolve_components(spec, {})[1])
    # For the default component options: MiB each plan level needs for a text-to-image request at 2K, and the download.
    spec["memory_plans"] = PLAN_LEVELS
    spec["memory"] = plan_requirements(declared_units(components))
    spec["download_gb"] = round(sum(float(COMPONENTS[name].get("size_gb", 0)) for name in components.values()), 1)
    return spec


SUPPORTED_MODELS = (
    model_entry(model_id="minimax-h3-image", pruned=False),
    model_entry(model_id="minimax-h3-image-pruned", pruned=True),
)
SUPPORTED_MODEL_IDS = tuple(str(item["id"]) for item in SUPPORTED_MODELS)
DEFAULT_MODEL = "minimax-h3-image-pruned"
MODELS_BY_ID = {str(item["id"]): item for item in SUPPORTED_MODELS}
SUPPORTED_COMPONENTS = tuple({"id": name, **spec} for name, spec in COMPONENTS.items())
COMPONENT_OPTION_KEYS = option_keys(SUPPORTED_MODELS)

LORA_CATEGORIES = ("style", "character", "concept", "effect")
COMPOSABLE_STACK_LIMIT = 4
# No builtin LoRAs: MiniMax-H3-Image adapters are registered or imported by the user.
LORAS: tuple[LoraRecord, ...] = ()

SERVER = {
    "protocol": "image-generation-v1",
    "supports_sessions": False,
    "supports_generation_cancellation": True,
    "default_concurrency": 1,
    "transport_scope": "local-filesystem",
}
FEATURES = {
    "supports_negative_prompt": False,
    "supports_guidance_scale": False,
    "supports_inference_steps": False,
    "supports_seed": True,
    "supports_lora": True,
    "supports_reference_images": True,
    "supports_transparent_background": False,
    "supports_editing": True,
    "supports_batch_editing": False,
    "supports_edit_mask": False,
    "supports_edit_bbox": False,
    "supports_prompt_enhancer": False,
    "supports_callback": False,
    "supports_batch_submit": False,
    "supported_modes": SUPPORTED_MODES,
    "supported_aspect_ratios": ASPECT_RATIOS,
    "supported_resolution_tiers": RESOLUTION_TIERS,
    "max_edit_input_images": MAX_REFERENCE_IMAGES,
    "composable_lora_limit": COMPOSABLE_STACK_LIMIT,
    # Both models are distilled: no negative prompt, no guidance, a fixed step count.
    "distilled_models_fix_sampler": True,
}

PROVIDERS = (
    {
        "kind": KIND,
        "provider": PROVIDER,
        "default_model": DEFAULT_MODEL,
        "sampler": {"kind": "distilled", "steps": PDD_STEPS},
        "features": FEATURES,
        "server": SERVER,
        "supported_models": SUPPORTED_MODELS,
        "supported_components": SUPPORTED_COMPONENTS,
    },
)


def component_catalog(root: Path) -> ComponentCatalog:
    """The declared components and models with their files under one models root.

    A pull links the conditioner files the video runtime's model domain, beside ``root``, already holds.
    """
    return ComponentCatalog(
        root=root, components=COMPONENTS, models=MODELS_BY_ID,
        linked_roots=dict.fromkeys(VIDEO_RUNTIME_COMPONENTS, root.parent / VIDEO_RUNTIME_DOMAIN),
    )


def loras_dir(root: Path) -> Path:
    return root / LORAS_DIRNAME


def model_scan_rules(root: Path) -> dict[tuple[str, str], ModelScanRule]:
    return {(KIND, PROVIDER): component_catalog(root).scan_rule()}


__all__ = [
    "ASPECT_RATIOS", "BASE_LICENSE", "BASE_REPO", "BASE_REVISION", "CANVAS_MULTIPLE",
    "COMFY_ADALN_CURVE", "COMFY_CONDITIONER_REPO", "COMFY_CONDITIONER_REVISION", "COMFY_REPO", "COMFY_REVISION",
    "COMPONENTS", "COMPONENT_OPTION_KEYS", "COMPOSABLE_STACK_LIMIT", "CONDITIONER_LICENSE", "CONDITIONER_REPO",
    "CONDITIONER_REVISION",
    "DEFAULT_CANVAS_PIXELS", "DEFAULT_MODEL", "DEFAULT_RESOLUTION_TIER", "FEATURES", "FORMAT_COMFY",
    "FORMAT_DIFFUSERS", "KIND", "LORAS", "LORA_CATEGORIES", "MAX_CANVAS_PIXELS", "MAX_REFERENCE_IMAGES",
    "MIN_GENERATION_PIXELS", "MODELS_BY_ID", "PDD_STEPS", "PROVIDER", "PROVIDERS", "PROVIDER_NAMES", "QUANT_INT8",
    "QUANT_NVFP4_AWQ", "QUANT_W4A8", "REFERENCE_SHORT_EDGE", "RESOLUTION_TIERS", "SHARED_COMPONENTS",
    "SUPPORTED_COMPONENTS", "SUPPORTED_MODELS",
    "SUPPORTED_MODEL_IDS", "TEXT_ENCODER_CHOICES", "TRANSFORMER_CHOICES", "UNIT_DEMANDS", "VIDEO_RUNTIME_COMPONENTS",
    "VIDEO_RUNTIME_DOMAIN", "VISION_SHORT_EDGE",
    "WHOLE_PLANS", "WORKFLOWS", "WORKFLOW_IMAGE", "component_catalog", "declared_units",
    "loras_dir", "model_scan_rules", "request_activations", "shard_files", "source",
]

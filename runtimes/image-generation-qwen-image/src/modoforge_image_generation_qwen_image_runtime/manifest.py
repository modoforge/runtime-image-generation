"""Provider, model, weight-component, LoRA catalogue and model-scan declarations for Qwen-Image 2.1.

One provider serves both models; a model's ``distilled`` flag is the sampling contract
(the Turbo checkpoint ships its own sigma grid and runs without guidance). A model is assembled
from components: its ``component_options`` map the weight options to the transformer, text
encoder and prompt rewriter files they select.

Quantized components are the Comfy-Org / community single-file checkpoints in ComfyUI's
``comfy_quant`` layout (comfy-kitchen kernels); bf16 components are the official diffusers shards.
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
PROVIDER = "qwen-image-2.1"
PROVIDER_NAMES = (PROVIDER,)

WORKFLOW_BASE = "base"
WORKFLOW_TURBO = "turbo"
WORKFLOWS = (WORKFLOW_BASE, WORKFLOW_TURBO)

TEXT_ENCODER_OFFICIAL = "official"
TEXT_ENCODER_HERETIC = "heretic"
PROMPT_ENHANCER_OFF = "off"
PROMPT_ENHANCER_OFFICIAL = "official"

BASE_REPO = "Qwen/Qwen-Image-2.1"
BASE_REVISION = "d26bb61231c349cf6b7896fa83353113880e1ba3"
TURBO_REPO = "Qwen/Qwen-Image-2.1-Turbo"
TURBO_REVISION = "fc13ba1986fcb905854dc8de2f52eee395f49b5b"
# ComfyUI repack: int8_convrot DiT (base + turbo), Qwen3-VL-8B encoder int8/w4a8, PE rewriters int8/w4a8.
COMFY_REPO = "Comfy-Org/Qwen-Image-2.1"
COMFY_REVISION = "aacf31a6d48e707f352ecba714cee0680da3479b"
# Community NVFP4 DiT (base workflow only): T1 all-NVFP4, T3 keeps blocks 0-3 / 28-31 in MXFP8.
NVFP4_DIT_REPO = "pottokao/Qwen-Image-2.1-DiT-NVFP4-ComfyUI"
NVFP4_DIT_REVISION = "38cf3d16ec9ddab482d95e9a91e0d729125a28db"
# Refusal-ablated Qwen3-VL-8B encoder (Apache-2.0): bf16 transformers shards plus ComfyUI-layout quantizations.
HERETIC_REPO = "pottokao/Qwen-Image-2.1-Text-Encoder-Heretic"
HERETIC_REVISION = "047e54342fc4bfcd2addd54049db9c90bb74731e"
HERETIC_INT8_REPO = "pottokao/Qwen-Image-2.1-Text-Encoder-Heretic-int8-convrot"
HERETIC_INT8_REVISION = "033b4bf23f8816b22c065309bc9b349953193978"
HERETIC_W4A8_REPO = "pottokao/Qwen-Image-2.1-Text-Encoder-Heretic-W4A8"
HERETIC_W4A8_REVISION = "a124d2d22da021263a15288a9853a262dda7b5ba"
HERETIC_NVFP4_REPO = "pottokao/Qwen-Image-2.1-Text-Encoder-Heretic-NVFP4"
HERETIC_NVFP4_REVISION = "c50e4a9aa91b0589e9efd636427ff7632fad5a55"
PE_T2I_REPO = "Qwen/Qwen-Image-2.1-PE-T2I"
PE_T2I_REVISION = "f3ed7985c788ad75b3ab7223e0c4c51e2a43545b"
PE_I2I_REPO = "Qwen/Qwen-Image-2.1-PE-I2I"
PE_I2I_REVISION = "72927bc08afc99b7888ceb7d7d51a12db3700bbd"

QWEN_RESEARCH_LICENSE = "Qwen-Research-License"
QWEN_RESEARCH_LICENSE_SOURCE = f"https://huggingface.co/{BASE_REPO}/blob/{BASE_REVISION}/LICENSE"
APACHE_LICENSE = "Apache-2.0"

LORAS_DIRNAME = "loras"

FORMAT_DIFFUSERS = "diffusers"
FORMAT_COMFY = "comfy"

ASPECT_RATIOS = ("1:1", "4:3", "3:4", "3:2", "2:3", "16:9", "9:16")
RESOLUTION_TIERS = ("1K", "2K")
DEFAULT_RESOLUTION_TIER = "1K"
CANVAS_MULTIPLE = 32
MAX_REFERENCE_IMAGES = 10
BASE_DEFAULT_STEPS = 40
TURBO_STEPS = 8

# Plan levels of a component that only runs whole.
WHOLE_PLANS = PLAN_LEVELS[:2]
# How each kind of component competes for the device (``memory_plan`` demands).
UNIT_DEMANDS = {
    "prompt_rewriter": DEMAND_WHOLE, "text_encoder": DEMAND_YIELD, "transformer": DEMAND_CLAIM, "vae": DEMAND_WHOLE,
}
# Activation estimates: device memory a phase reserves beyond its weights, allocator slack included, profiled on
# a 24 GB RTX 3090 Ti. An edit's transformer caches its condition-image tokens (``condition_per_pixel``) and its
# prompt tokens (``edit_prompt_mib``, sized for a rewritten prompt); ``vision_per_pixel`` is what a
# vision-language model spends reading an image.
TRANSFORMER_ACTIVATION = {"activation_per_pixel": 1300, "condition_per_pixel": 3200, "edit_prompt_mib": 512}
TEXT_ENCODER_ACTIVATION = {"activation_mib": 1024, "vision_per_pixel": 1200}
# ``tile_sides``: what the VAE falls back to, largest first, when a frame does not fit the device whole.
VAE_ACTIVATION = {"activation_per_pixel": 8400, "tile_sides": (1024, 512, 256)}
# A rewriter's vocabulary head costs 2.2 GiB per token step; the editing one reads its condition images
# downscaled to share ``vision_pixels``.
REWRITER_ACTIVATION = {"activation_mib": 3072, "vision_per_pixel": 1200}
REWRITER_VISION_PIXELS = 1024 * 1024
DEFAULT_CANVAS_PIXELS = 1024 * 1024


def shard_files(prefix: str, total: int) -> tuple[str, ...]:
    return tuple(f"{prefix}-{index:05d}-of-{total:05d}.safetensors" for index in range(1, total + 1))


def source(repo: str, revision: str, subfolder: str, files: tuple[str, ...]) -> dict[str, Any]:
    return {"repo": repo, "revision": revision, "subfolder": subfolder, "files": files}


TRANSFORMER_FILES = (
    "config.json", "diffusion_pytorch_model.safetensors.index.json",
    *shard_files("diffusion_pytorch_model", 2),
)
TRANSFORMER_CONFIG_FILES = ("config.json",)
TEXT_ENCODER_FILES = (
    "config.json", "generation_config.json", "model.safetensors.index.json",
    *shard_files("model", 4),
)
TEXT_ENCODER_CONFIG_FILES = ("config.json", "generation_config.json")
HERETIC_TEXT_ENCODER_FILES = (
    *TEXT_ENCODER_FILES, "LICENSE", "NOTICE", "chat_template.jinja", "processor_config.json",
    "tokenizer.json", "tokenizer_config.json",
)
HERETIC_TEXT_ENCODER_CONFIG_FILES = (*TEXT_ENCODER_CONFIG_FILES, "LICENSE", "NOTICE")
VAE_FILES = ("config.json", "diffusion_pytorch_model.safetensors")
PROCESSOR_FILES = (
    "added_tokens.json", "chat_template.jinja", "merges.txt", "preprocessor_config.json",
    "special_tokens_map.json", "tokenizer.json", "tokenizer_config.json",
    "video_preprocessor_config.json", "vocab.json",
)
TURBO_PROCESSOR_FILES = (
    "chat_template.jinja", "processor_config.json", "tokenizer.json", "tokenizer_config.json",
)
SCHEDULER_FILES = ("scheduler_config.json",)
PIPELINE_INDEX_FILES = ("model_index.json", "LICENSE")
# Everything a Qwen3.5 rewriter needs besides its weights: architecture, processor, chat template, system prompt.
PROMPT_REWRITER_SUPPORT_FILES = (
    "LICENSE", "chat_template.jinja", "config.json", "generation_config.json", "processor_config.json",
    "system_prompt.txt", "tokenizer.json", "tokenizer_config.json",
)

QUANT_INT8 = "int8_convrot"
QUANT_W4A8 = "w4a8"
QUANT_NVFP4 = "nvfp4"
QUANT_NVFP4_MXFP8 = "nvfp4+mxfp8"


def comfy_transformer(workflow: str, precision: str, weights: dict[str, Any], config_source: dict[str, Any], size_gb: float, quantization: str, memory: dict[str, Any]) -> dict[str, Any]:
    """A ComfyUI-layout DiT: one quantized safetensors file plus the diffusers ``config.json`` it is rebuilt from."""
    return {
        "kind": "transformer", "workflow": workflow, "precision": precision, "format": FORMAT_COMFY,
        "quantization": quantization, "size_gb": size_gb, "memory_plans": PLAN_LEVELS, "memory": memory,
        "license": QWEN_RESEARCH_LICENSE, "sources": (weights, config_source),
    }


def comfy_text_encoder(variant: str, precision: str, weights: dict[str, Any], config_source: dict[str, Any], size_gb: float, quantization: str, license_name: str, memory: dict[str, Any]) -> dict[str, Any]:
    """A ComfyUI-layout Qwen3-VL-8B encoder plus the transformers config it is rebuilt from."""
    return {
        "kind": "text_encoder", "variant": variant, "precision": precision, "format": FORMAT_COMFY,
        "quantization": quantization, "size_gb": size_gb, "memory_plans": PLAN_LEVELS, "memory": memory,
        "license": license_name, "sources": (weights, config_source),
    }


def comfy_prompt_rewriter(task: str, precision: str, filename: str, size_gb: float, quantization: str, repo: str, revision: str, mib: int) -> dict[str, Any]:
    """Comfy-Org's quantized PE rewriter plus the official repo's processor/system-prompt files."""
    vision = {"vision_pixels": REWRITER_VISION_PIXELS} if task == "i2i" else {}
    return {
        "kind": "prompt_rewriter", "task": task, "precision": precision, "format": FORMAT_COMFY,
        "quantization": quantization, "size_gb": size_gb,
        "memory_plans": WHOLE_PLANS, "memory": {"mib": mib, **REWRITER_ACTIVATION, **vision},
        "license": QWEN_RESEARCH_LICENSE,
        "sources": (
            source(COMFY_REPO, COMFY_REVISION, "text_encoders", (filename,)),
            source(repo, revision, "", PROMPT_REWRITER_SUPPORT_FILES),
        ),
    }


BASE_TRANSFORMER_CONFIG = source(BASE_REPO, BASE_REVISION, "transformer", TRANSFORMER_CONFIG_FILES)
TURBO_TRANSFORMER_CONFIG = source(TURBO_REPO, TURBO_REVISION, "transformer", TRANSFORMER_CONFIG_FILES)
OFFICIAL_TEXT_ENCODER_CONFIG = source(BASE_REPO, BASE_REVISION, "text_encoder", TEXT_ENCODER_CONFIG_FILES)
HERETIC_TEXT_ENCODER_CONFIG = source(HERETIC_REPO, HERETIC_REVISION, "", HERETIC_TEXT_ENCODER_CONFIG_FILES)

# ``memory`` holds loaded sizes in MiB as ``scripts/validate_memory_manifest.py --print`` reports them.
COMPONENTS: dict[str, dict[str, Any]] = {
    "transformer-2.1-bf16": {
        "kind": "transformer", "workflow": WORKFLOW_BASE, "precision": "bf16", "format": FORMAT_DIFFUSERS,
        "size_gb": 14.2, "license": QWEN_RESEARCH_LICENSE,
        "memory_plans": PLAN_LEVELS, "memory": stack_memory(260, 32, 417, 13313, **TRANSFORMER_ACTIVATION),
        "sources": (source(BASE_REPO, BASE_REVISION, "transformer", TRANSFORMER_FILES),),
    },
    "transformer-2.1-int8": comfy_transformer(
        WORKFLOW_BASE, "int8",
        source(COMFY_REPO, COMFY_REVISION, "diffusion_models", ("qwen_image_2.1_int8_convrot.safetensors",)),
        BASE_TRANSFORMER_CONFIG, 7.3, QUANT_INT8, stack_memory(260, 32, 209, 6662, **TRANSFORMER_ACTIVATION),
    ),
    "transformer-2.1-nvfp4": comfy_transformer(
        WORKFLOW_BASE, "nvfp4",
        source(NVFP4_DIT_REPO, NVFP4_DIT_REVISION, "", ("qwen_image_2.1_nvfp4.safetensors",)),
        BASE_TRANSFORMER_CONFIG, 4.2, QUANT_NVFP4, stack_memory(260, 32, 118, 3745, **TRANSFORMER_ACTIVATION),
    ),
    "transformer-2.1-nvfp4-t3": comfy_transformer(
        WORKFLOW_BASE, "nvfp4-t3",
        source(NVFP4_DIT_REPO, NVFP4_DIT_REVISION, "", ("qwen_image_2.1_nvfp4_T3.safetensors",)),
        BASE_TRANSFORMER_CONFIG, 5.0, QUANT_NVFP4_MXFP8, stack_memory(260, 32, 215, 4525, **TRANSFORMER_ACTIVATION),
    ),
    "transformer-2.1-turbo-bf16": {
        "kind": "transformer", "workflow": WORKFLOW_TURBO, "precision": "bf16", "format": FORMAT_DIFFUSERS,
        "size_gb": 14.2, "license": QWEN_RESEARCH_LICENSE,
        "memory_plans": PLAN_LEVELS, "memory": stack_memory(260, 32, 417, 13313, **TRANSFORMER_ACTIVATION),
        "sources": (source(TURBO_REPO, TURBO_REVISION, "transformer", TRANSFORMER_FILES),),
    },
    "transformer-2.1-turbo-int8": comfy_transformer(
        WORKFLOW_TURBO, "int8",
        source(COMFY_REPO, COMFY_REVISION, "diffusion_models", ("qwen_image_2.1_turbo_int8_convrot.safetensors",)),
        TURBO_TRANSFORMER_CONFIG, 7.3, QUANT_INT8, stack_memory(260, 32, 209, 6662, **TRANSFORMER_ACTIVATION),
    ),
    # 2026-11-13 wl tensor-level check: ``Qwen-Image-2.1/text_encoder`` is byte-identical to
    # ``Qwen/Qwen3-VL-8B-Instruct`` (750/750 tensors) and to the Turbo repo's single-file encoder,
    # so the official encoder is Apache-2.0 and one copy serves both workflows.
    "text_encoder-qwen3vl8b-bf16": {
        "kind": "text_encoder", "variant": TEXT_ENCODER_OFFICIAL, "precision": "bf16", "format": FORMAT_DIFFUSERS,
        "size_gb": 17.5, "license": APACHE_LICENSE,
        "memory_plans": PLAN_LEVELS, "memory": stack_memory(3474, 36, 369, 13249, **TEXT_ENCODER_ACTIVATION),
        "sources": (source(BASE_REPO, BASE_REVISION, "text_encoder", TEXT_ENCODER_FILES),),
    },
    "text_encoder-qwen3vl8b-int8": comfy_text_encoder(
        TEXT_ENCODER_OFFICIAL, "int8",
        source(COMFY_REPO, COMFY_REVISION, "text_encoders", ("qwen3vl_8b_int8_convrot.safetensors",)),
        OFFICIAL_TEXT_ENCODER_CONFIG, 9.4, QUANT_INT8, APACHE_LICENSE,
        stack_memory(2881, 36, 185, 6630, **TEXT_ENCODER_ACTIVATION),
    ),
    "text_encoder-qwen3vl8b-w4a8": comfy_text_encoder(
        TEXT_ENCODER_OFFICIAL, "w4a8",
        source(COMFY_REPO, COMFY_REVISION, "text_encoders", ("qwen3vl_8b_w4a8.safetensors",)),
        OFFICIAL_TEXT_ENCODER_CONFIG, 6.3, QUANT_W4A8, APACHE_LICENSE,
        stack_memory(2881, 36, 104, 3732, **TEXT_ENCODER_ACTIVATION),
    ),
    "text_encoder-heretic-bf16": {
        "kind": "text_encoder", "variant": TEXT_ENCODER_HERETIC, "precision": "bf16", "format": FORMAT_DIFFUSERS,
        "size_gb": 17.5, "license": APACHE_LICENSE,
        "memory_plans": PLAN_LEVELS, "memory": stack_memory(3474, 36, 369, 13249, **TEXT_ENCODER_ACTIVATION),
        "sources": (source(HERETIC_REPO, HERETIC_REVISION, "", HERETIC_TEXT_ENCODER_FILES),),
    },
    "text_encoder-heretic-int8": comfy_text_encoder(
        TEXT_ENCODER_HERETIC, "int8",
        source(HERETIC_INT8_REPO, HERETIC_INT8_REVISION, "", ("qwen3vl_8b_int8_convrot_heretic.safetensors",)),
        HERETIC_TEXT_ENCODER_CONFIG, 9.4, QUANT_INT8, APACHE_LICENSE,
        stack_memory(2881, 36, 185, 6630, **TEXT_ENCODER_ACTIVATION),
    ),
    "text_encoder-heretic-w4a8": comfy_text_encoder(
        TEXT_ENCODER_HERETIC, "w4a8",
        source(HERETIC_W4A8_REPO, HERETIC_W4A8_REVISION, "", ("qwen3vl_8b_w4a8_heretic.safetensors",)),
        HERETIC_TEXT_ENCODER_CONFIG, 6.3, QUANT_W4A8, APACHE_LICENSE,
        stack_memory(2881, 36, 104, 3732, **TEXT_ENCODER_ACTIVATION),
    ),
    "text_encoder-heretic-nvfp4": comfy_text_encoder(
        TEXT_ENCODER_HERETIC, "nvfp4",
        source(HERETIC_NVFP4_REPO, HERETIC_NVFP4_REVISION, "", ("qwen3vl_8b_nvfp4_heretic.safetensors",)),
        HERETIC_TEXT_ENCODER_CONFIG, 6.3, QUANT_NVFP4, APACHE_LICENSE,
        stack_memory(2881, 36, 104, 3727, **TEXT_ENCODER_ACTIVATION),
    ),
    "vae": {
        "kind": "vae", "format": FORMAT_DIFFUSERS, "size_gb": 1.4, "license": QWEN_RESEARCH_LICENSE,
        "memory_plans": WHOLE_PLANS, "memory": {"mib": 645, **VAE_ACTIVATION},
        "sources": (source(BASE_REPO, BASE_REVISION, "vae", VAE_FILES),),
    },
    "vae-turbo": {
        "kind": "vae", "format": FORMAT_DIFFUSERS, "size_gb": 0.7, "license": QWEN_RESEARCH_LICENSE,
        "memory_plans": WHOLE_PLANS, "memory": {"mib": 645, **VAE_ACTIVATION},
        "sources": (source(TURBO_REPO, TURBO_REVISION, "vae", VAE_FILES),),
    },
    "processor": {
        "kind": "processor", "format": FORMAT_DIFFUSERS, "license": QWEN_RESEARCH_LICENSE,
        "sources": (source(BASE_REPO, BASE_REVISION, "processor", PROCESSOR_FILES),),
    },
    "processor-turbo": {
        "kind": "processor", "format": FORMAT_DIFFUSERS, "license": QWEN_RESEARCH_LICENSE,
        "sources": (source(TURBO_REPO, TURBO_REVISION, "processor", TURBO_PROCESSOR_FILES),),
    },
    "scheduler": {
        "kind": "scheduler", "format": FORMAT_DIFFUSERS, "license": QWEN_RESEARCH_LICENSE,
        "sources": (source(BASE_REPO, BASE_REVISION, "scheduler", SCHEDULER_FILES),),
    },
    "scheduler-turbo": {
        "kind": "scheduler", "format": FORMAT_DIFFUSERS, "license": QWEN_RESEARCH_LICENSE,
        "sources": (source(TURBO_REPO, TURBO_REVISION, "scheduler", SCHEDULER_FILES),),
    },
    "pipeline-index-2.1": {
        "kind": "pipeline_index", "format": FORMAT_DIFFUSERS, "license": QWEN_RESEARCH_LICENSE,
        "sources": (source(BASE_REPO, BASE_REVISION, "", PIPELINE_INDEX_FILES),),
    },
    "pipeline-index-turbo": {
        "kind": "pipeline_index", "format": FORMAT_DIFFUSERS, "license": QWEN_RESEARCH_LICENSE,
        "sources": (source(TURBO_REPO, TURBO_REVISION, "", PIPELINE_INDEX_FILES),),
    },
    "prompt_rewriter-pe-t2i-int8": comfy_prompt_rewriter(
        "t2i", "int8", "qwen3.5_9b_qwen_image_2.1_pe_t2i.int8_convrot.safetensors", 9.5, QUANT_INT8,
        PE_T2I_REPO, PE_T2I_REVISION, 10002,
    ),
    "prompt_rewriter-pe-t2i-w4a8": comfy_prompt_rewriter(
        "t2i", "w4a8", "qwen3.5_9b_qwen_image_2.1_pe_t2i_w4a8.safetensors", 6.7, QUANT_W4A8,
        PE_T2I_REPO, PE_T2I_REVISION, 7118,
    ),
    "prompt_rewriter-pe-i2i-int8": comfy_prompt_rewriter(
        "i2i", "int8", "qwen3.5_9b_qwen_image_2.1_pe_i2i.int8_convrot.safetensors", 9.5, QUANT_INT8,
        PE_I2I_REPO, PE_I2I_REVISION, 10002,
    ),
    "prompt_rewriter-pe-i2i-w4a8": comfy_prompt_rewriter(
        "i2i", "w4a8", "qwen3.5_9b_qwen_image_2.1_pe_i2i_w4a8.safetensors", 6.7, QUANT_W4A8,
        PE_I2I_REPO, PE_I2I_REVISION, 7118,
    ),
}

WORKFLOW_COMPONENTS = {
    WORKFLOW_BASE: ("vae", "processor", "scheduler", "pipeline-index-2.1"),
    WORKFLOW_TURBO: ("vae-turbo", "processor-turbo", "scheduler-turbo", "pipeline-index-turbo"),
}
# Component option rows, in order of preference (``modoforge_runtime_protocol.components``). INT8 leads:
# its kernels are native from Ampere on, NVFP4 and MXFP8 need Blackwell for theirs.
TRANSFORMER_CHOICES = {
    WORKFLOW_BASE: (
        ("int8", ("transformer-2.1-int8",)), ("bf16", ("transformer-2.1-bf16",)),
        ("nvfp4", ("transformer-2.1-nvfp4",)), ("nvfp4-t3", ("transformer-2.1-nvfp4-t3",)),
    ),
    WORKFLOW_TURBO: (
        ("int8", ("transformer-2.1-turbo-int8",)), ("bf16", ("transformer-2.1-turbo-bf16",)),
    ),
}
# W4A8 is the 4-bit encoder whose kernel is native from Ampere on.
TEXT_ENCODER_CHOICES = (
    (TEXT_ENCODER_OFFICIAL, "int8", ("text_encoder-qwen3vl8b-int8",)),
    (TEXT_ENCODER_OFFICIAL, "bf16", ("text_encoder-qwen3vl8b-bf16",)),
    (TEXT_ENCODER_OFFICIAL, "w4a8", ("text_encoder-qwen3vl8b-w4a8",)),
    (TEXT_ENCODER_HERETIC, "int8", ("text_encoder-heretic-int8",)),
    (TEXT_ENCODER_HERETIC, "bf16", ("text_encoder-heretic-bf16",)),
    (TEXT_ENCODER_HERETIC, "w4a8", ("text_encoder-heretic-w4a8",)),
    (TEXT_ENCODER_HERETIC, "nvfp4", ("text_encoder-heretic-nvfp4",)),
)
# A row holds the rewriters of both tasks: text-to-image and editing.
PROMPT_ENHANCER_CHOICES = (
    (PROMPT_ENHANCER_OFF, None, ()),
    (PROMPT_ENHANCER_OFFICIAL, "int8", ("prompt_rewriter-pe-t2i-int8", "prompt_rewriter-pe-i2i-int8")),
    (PROMPT_ENHANCER_OFFICIAL, "w4a8", ("prompt_rewriter-pe-t2i-w4a8", "prompt_rewriter-pe-i2i-w4a8")),
)

CAPABILITIES = (
    "text_to_image", "image_editing", "multi_reference_editing", "transparent_background",
    "style_lora",
)
SUPPORTED_MODES = ("text_to_image", "image_edit")


def request_activations(components: Mapping[str, str], *, pixels: int, condition_pixels: Sequence[int], frame_pixels: int) -> dict[str, int]:
    """Activation estimate, in bytes, of each pipeline unit (the selected ``components`` by role) for one request.

    ``condition_pixels`` are the condition images as the pipeline resizes them; ``frame_pixels`` is
    what the VAE works on at a time (a tile when the canvas does not fit the device).
    """
    transformer, text_encoder, vae = (
        COMPONENTS[components[role]]["memory"] for role in ("transformer", "text_encoder", "vae")
    )
    conditioned = sum(condition_pixels)
    edit = transformer["condition_per_pixel"] * conditioned + transformer["edit_prompt_mib"] * MIB if conditioned else 0
    return {
        "text_encoder": text_encoder["activation_mib"] * MIB + text_encoder["vision_per_pixel"] * conditioned,
        "transformer": transformer["activation_per_pixel"] * pixels + edit,
        "vae": vae["activation_per_pixel"] * frame_pixels,
    }


def rewriter_activation(component_id: str) -> int:
    memory = COMPONENTS[component_id]["memory"]
    return memory["activation_mib"] * MIB + memory["vision_per_pixel"] * memory.get("vision_pixels", 0)


def declared_units(components: Mapping[str, str], *, tiled: bool = True) -> list[Unit]:
    """Units of a default text-to-image request as the manifest declares them, in pipeline order.

    ``tiled`` counts the VAE at its smallest tile, the least the components need; otherwise it decodes the canvas whole.
    """
    side = min(COMPONENTS[components["vae"]]["memory"]["tile_sides"])
    activations = request_activations(
        components, pixels=DEFAULT_CANVAS_PIXELS, condition_pixels=(),
        frame_pixels=side * side if tiled else DEFAULT_CANVAS_PIXELS,
    )
    units = [
        declared_unit(role, UNIT_DEMANDS["prompt_rewriter"], COMPONENTS[name], rewriter_activation(name))
        for role, name in components.items() if COMPONENTS[name]["kind"] == "prompt_rewriter"
    ]
    for role in ("text_encoder", "transformer", "vae"):
        units.append(declared_unit(role, UNIT_DEMANDS[role], COMPONENTS[components[role]], activations[role]))
    return units


def model_entry(*, model_id: str, workflow: str) -> dict[str, object]:
    repo, revision = (BASE_REPO, BASE_REVISION) if workflow == WORKFLOW_BASE else (TURBO_REPO, TURBO_REVISION)
    spec: dict[str, object] = {
        "id": model_id,
        "status": "implemented",
        "workflow": workflow,
        "distilled": workflow == WORKFLOW_TURBO,
        "components": WORKFLOW_COMPONENTS[workflow],
        "component_options": {
            "transformer": {"parameters": ("model_precision",), "choices": TRANSFORMER_CHOICES[workflow]},
            "text_encoder": {"parameters": ("text_encoder", "text_encoder_precision"), "choices": TEXT_ENCODER_CHOICES},
            "prompt_enhancer": {
                "parameters": ("prompt_enhancer", "prompt_enhancer_precision"), "choices": PROMPT_ENHANCER_CHOICES,
            },
        },
        "source": f"https://huggingface.co/{repo}/tree/{revision}",
        "license": QWEN_RESEARCH_LICENSE,
        "license_source": QWEN_RESEARCH_LICENSE_SOURCE,
        "commercial_use": False,
        "capabilities": CAPABILITIES,
        "supported_modes": SUPPORTED_MODES,
        "default_steps": TURBO_STEPS if workflow == WORKFLOW_TURBO else BASE_DEFAULT_STEPS,
        "canvas_multiple": CANVAS_MULTIPLE,
        "default_resolution_tier": DEFAULT_RESOLUTION_TIER,
        "max_reference_images": MAX_REFERENCE_IMAGES,
    }
    components = component_roles(COMPONENTS, resolve_components(spec, {})[1])
    # For the default component options: MiB each plan level needs for a default request, and the download.
    spec["memory_plans"] = PLAN_LEVELS
    spec["memory"] = plan_requirements(declared_units(components), declared_units(components, tiled=False))
    spec["download_gb"] = round(sum(float(COMPONENTS[name].get("size_gb", 0)) for name in components.values()), 1)
    return spec


SUPPORTED_MODELS = (
    model_entry(model_id="qwen-image-2.1", workflow=WORKFLOW_BASE),
    model_entry(model_id="qwen-image-2.1-turbo", workflow=WORKFLOW_TURBO),
)
SUPPORTED_MODEL_IDS = tuple(str(item["id"]) for item in SUPPORTED_MODELS)
DEFAULT_MODEL = "qwen-image-2.1-turbo"
MODELS_BY_ID = {str(item["id"]): item for item in SUPPORTED_MODELS}
SUPPORTED_COMPONENTS = tuple({"id": name, **spec} for name, spec in COMPONENTS.items())
COMPONENT_OPTION_KEYS = option_keys(SUPPORTED_MODELS)

LORA_CATEGORIES = ("style", "character", "concept", "effect")
COMPOSABLE_STACK_LIMIT = 4
# No builtin LoRAs yet: Qwen-Image 2.1 adapters are registered or imported by the user.
LORAS: tuple[LoraRecord, ...] = ()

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
    "supports_reference_images": True,
    "supports_transparent_background": True,
    "supports_editing": True,
    "supports_batch_editing": False,
    "supports_edit_mask": False,
    "supports_edit_bbox": False,
    "supports_prompt_enhancer": True,
    "supports_callback": False,
    "supports_batch_submit": False,
    "supported_modes": SUPPORTED_MODES,
    "supported_aspect_ratios": ASPECT_RATIOS,
    "supported_resolution_tiers": RESOLUTION_TIERS,
    "max_edit_input_images": MAX_REFERENCE_IMAGES,
    "composable_lora_limit": COMPOSABLE_STACK_LIMIT,
    # The distilled model ignores negative prompt, guidance and step count.
    "distilled_models_fix_sampler": True,
}

PROVIDERS = (
    {
        "kind": KIND,
        "provider": PROVIDER,
        "default_model": DEFAULT_MODEL,
        "sampler": {"kind": "model", "base_default_steps": BASE_DEFAULT_STEPS, "distilled_steps": TURBO_STEPS},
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
    "APACHE_LICENSE", "ASPECT_RATIOS", "BASE_DEFAULT_STEPS", "BASE_REPO", "BASE_REVISION", "CANVAS_MULTIPLE",
    "COMFY_REPO", "COMFY_REVISION", "COMPONENTS", "COMPONENT_OPTION_KEYS", "COMPOSABLE_STACK_LIMIT",
    "DEFAULT_CANVAS_PIXELS", "DEFAULT_MODEL",
    "DEFAULT_RESOLUTION_TIER", "FEATURES", "FORMAT_COMFY", "FORMAT_DIFFUSERS",
    "HERETIC_INT8_REPO", "HERETIC_INT8_REVISION", "HERETIC_NVFP4_REPO", "HERETIC_NVFP4_REVISION", "HERETIC_REPO",
    "HERETIC_REVISION", "HERETIC_W4A8_REPO", "HERETIC_W4A8_REVISION", "KIND", "LORAS", "LORA_CATEGORIES",
    "MAX_REFERENCE_IMAGES", "MODELS_BY_ID", "NVFP4_DIT_REPO", "NVFP4_DIT_REVISION", "PE_I2I_REPO",
    "PE_I2I_REVISION", "PE_T2I_REPO", "PE_T2I_REVISION", "PROMPT_ENHANCER_CHOICES", "PROMPT_ENHANCER_OFF",
    "PROMPT_ENHANCER_OFFICIAL", "PROVIDER",
    "PROVIDERS", "PROVIDER_NAMES", "QUANT_INT8", "QUANT_NVFP4", "QUANT_NVFP4_MXFP8", "QUANT_W4A8",
    "QWEN_RESEARCH_LICENSE", "RESOLUTION_TIERS", "REWRITER_VISION_PIXELS",
    "SUPPORTED_COMPONENTS", "SUPPORTED_MODELS", "SUPPORTED_MODEL_IDS",
    "TEXT_ENCODER_CHOICES", "TEXT_ENCODER_HERETIC", "TEXT_ENCODER_OFFICIAL", "TRANSFORMER_CHOICES",
    "TURBO_REPO", "TURBO_REVISION", "TURBO_STEPS", "UNIT_DEMANDS", "WHOLE_PLANS", "WORKFLOWS", "WORKFLOW_BASE",
    "WORKFLOW_COMPONENTS", "WORKFLOW_TURBO", "component_catalog",
    "declared_units", "loras_dir", "model_scan_rules", "request_activations",
    "rewriter_activation", "shard_files", "source",
]

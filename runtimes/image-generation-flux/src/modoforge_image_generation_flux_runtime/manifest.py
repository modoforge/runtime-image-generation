"""Provider, model, weight-component, LoRA catalogue and model-scan declarations for the FLUX runtime.

One provider serves two engine families, selected by the model's ``family``: ``flux2``
drives ``Flux2KleinPipeline`` over the FLUX.2 [klein] 4B/9B checkpoints, ``flux3`` drives
the FLUX 3 Image Klein modular pipeline. A model is a network and its ``distilled`` flag the
sampling contract; its ``component_options`` map the weight options to the transformer, text
encoder, VAE and prompt upsampler files they select.

Every weight is a published file: bf16 components are the official diffusers / transformers
shards, quantized ones are Comfy-Org's and BFL's comfy-kitchen files. Text encoders are
truncated at load time to the layers the pipelines read (``keep_layers``).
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
PROVIDER = "flux"
PROVIDER_NAMES = (PROVIDER,)

FAMILY_FLUX2 = "flux2"
FAMILY_FLUX3 = "flux3"
FAMILIES = (FAMILY_FLUX2, FAMILY_FLUX3)

TEXT_ENCODER_OFFICIAL = "official"
TEXT_ENCODER_ABLITERATED = "abliterated"
VAE_DECODER_FULL = "full"
VAE_DECODER_SMALL = "small"
PROMPT_ENHANCER_OFF = "off"
PROMPT_ENHANCER_OFFICIAL = "official"
PROMPT_ENHANCER_ABLITERATED = "abliterated"

# LoRA workflows follow the transformer architecture and size; adapters do not cross them.
WORKFLOW_FLUX2_4B = "flux2-klein-4b"
WORKFLOW_FLUX2_9B = "flux2-klein-9b"
WORKFLOW_FLUX3 = "flux3-klein"
WORKFLOWS = (WORKFLOW_FLUX2_4B, WORKFLOW_FLUX2_9B, WORKFLOW_FLUX3)

K4_REPO = "black-forest-labs/FLUX.2-klein-4B"
K4_REVISION = "e7b7dc27f91deacad38e78976d1f2b499d76a294"
K4B_REPO = "black-forest-labs/FLUX.2-klein-base-4B"
K4B_REVISION = "a3b4f4849157f664bdbc776fd7453c2783562f4d"
K9_REPO = "black-forest-labs/FLUX.2-klein-9B"
K9_REVISION = "92196c8e11f7b6cf2b7493e037d8c5345c559216"
K9B_REPO = "black-forest-labs/FLUX.2-klein-base-9B"
K9B_REVISION = "32773329fbe7e81a90ef971740e8ba4b0364ecf3"
COMFY_K4_REPO = "Comfy-Org/Flux-2-Klein-4B"
COMFY_K4_REVISION = "5b3abca5c0dc1ecd4eaf3340868d09063fc1c965"
COMFY_K9_REPO = "Comfy-Org/Flux-2-Klein-9B"
COMFY_K9_REVISION = "1138ce884c8e977cdacacbe779784fec4426bb3f"
SMALL_DECODER_REPO = "black-forest-labs/FLUX.2-small-decoder"
SMALL_DECODER_REVISION = "a3efc24f613ef42d9428af62fdbd6f5fd8856c4a"
F3_REPO = "black-forest-labs/flux-3-image-klein"
F3_REVISION = "09561231f44e41381c461caf53d5452005a60ac9"
F3B_REPO = "black-forest-labs/flux-3-image-klein-base"
F3B_REVISION = "a83ce283b1daa2f3d782645ae7b06c8e73af1b41"
F3_COMFY_REPO = "black-forest-labs/flux-3-image-klein-comfy"
F3_COMFY_REVISION = "9d36114cf7a2e03a45c28f5cc4987d20ebfdb6c1"
PUP_REPO = "black-forest-labs/flux-3-image-klein-pup"
PUP_REVISION = "a57899549f8f6f64c6c4d88db30827d496ff76d0"
PUP_ABLITERATED_REPO = "prithivMLmods/flux-3-image-klein-prompt-upsampler-abliterated"
PUP_ABLITERATED_REVISION = "c707a67fe48eb6aeb65862595e775e7b6bcabf04"
QWEN3_4B_ABLITERATED_REPO = "huihui-ai/Qwen3-4B-abliterated"
QWEN3_4B_ABLITERATED_REVISION = "ee287eefef0ed77424a83c2bef5fbc145cc3bbad"
QWEN3_8B_ABLITERATED_REPO = "huihui-ai/Huihui-Qwen3-8B-abliterated-v2"
QWEN3_8B_ABLITERATED_REVISION = "7d89db76029281fd8f3e6698a8e30738608105a9"
QWEN3VL_4B_ABLITERATED_REPO = "huihui-ai/Huihui-Qwen3-VL-4B-Instruct-abliterated"
QWEN3VL_4B_ABLITERATED_REVISION = "ce72a7c22aacb493fb94478de3bfbe834c61844a"

APACHE_LICENSE = "Apache-2.0"
FLUX_NON_COMMERCIAL_LICENSE = "FLUX-Non-Commercial-License"
FLUX_KOMMUNITY_LICENSE = "FLUX-Kommunity-License"
LICENSE_SOURCES = {
    APACHE_LICENSE: f"https://huggingface.co/{K4_REPO}/blob/{K4_REVISION}/LICENSE.md",
    FLUX_NON_COMMERCIAL_LICENSE: f"https://huggingface.co/{K9_REPO}/blob/{K9_REVISION}/LICENSE.md",
    FLUX_KOMMUNITY_LICENSE: f"https://huggingface.co/{F3_REPO}/blob/{F3_REVISION}/LICENSE.md",
}
# Repositories that hand out files only to accounts that accepted their license.
GATED_REPOS = frozenset({K9_REPO, K9B_REPO, F3_REPO, F3B_REPO, F3_COMFY_REPO, QWEN3_4B_ABLITERATED_REPO})

LORAS_DIRNAME = "loras"

# ``diffusers``: config directories loaded by diffusers / transformers ``from_pretrained``.
# ``safetensors``: unquantized weight files read by the runtime's own loader.
# ``comfy``: comfy-kitchen quantized weight files read by the same loader.
FORMAT_DIFFUSERS = "diffusers"
FORMAT_SAFETENSORS = "safetensors"
FORMAT_COMFY = "comfy"
# Quantization labels of the published comfy-kitchen files.
QUANT_INT8 = "int8_convrot"
QUANT_NVFP4 = "nvfp4"
QUANT_W4A8 = "w4a8"
# Comfy-Org's mixed-precision Qwen3 encoders keep bf16, fp8 and nvfp4 linears side by side;
# the label names the dominant format.
QUANT_FP8_MIXED = "fp8_mixed"
QUANT_FP4_MIXED = "fp4_mixed"

ASPECT_RATIOS = ("1:1", "4:3", "3:4", "3:2", "2:3", "16:9", "9:16")
RESOLUTION_TIERS = ("1K", "2K")
DEFAULT_RESOLUTION_TIER = "1K"
CANVAS_MULTIPLE = 16
MAX_REFERENCE_IMAGES = 10
MAX_BOXES = 16

FLUX2_DISTILLED_STEPS = 4
FLUX2_BASE_DEFAULT_STEPS = 50
FLUX2_BASE_DEFAULT_GUIDANCE = 4.0
FLUX3_DISTILLED_DEFAULT_STEPS = 16
FLUX3_DISTILLED_STEP_RANGE = (4, 16)
FLUX3_BASE_DEFAULT_STEPS = 50
FLUX3_BASE_DEFAULT_GUIDANCE = 3.5
# Hidden-state layers the pipelines stack into the prompt embedding. The loader builds each
# encoder with ``keep_layers`` decoder layers: one beyond the last tap, so that tap never
# becomes transformers' normalized ``hidden_states[-1]``.
FLUX2_TEXT_ENCODER_OUT_LAYERS = (9, 18, 27)
FLUX3_TEXT_ENCODER_OUT_LAYERS = (4, 8, 12, 16, 20, 24, 28, 32)
FLUX2_TEXT_ENCODER_KEEP_LAYERS = 28
FLUX3_TEXT_ENCODER_KEEP_LAYERS = 33

# Plan levels of a component that only runs whole.
WHOLE_PLANS = PLAN_LEVELS[:2]
# How each kind of component competes for the device (``memory_plan`` demands).
UNIT_DEMANDS = {
    "prompt_upsampler": DEMAND_WHOLE, "text_encoder": DEMAND_YIELD, "transformer": DEMAND_CLAIM, "vae": DEMAND_WHOLE,
}
# Activation estimates: device memory a phase reserves beyond its weights, allocator slack included, profiled on
# a 24 GB RTX 3090 Ti. A reference image's tokens cost the denoise what canvas pixels do.
TRANSFORMER_ACTIVATION = {FAMILY_FLUX2: {"activation_per_pixel": 1700}, FAMILY_FLUX3: {"activation_per_pixel": 1400}}
TEXT_ENCODER_ACTIVATION = {"activation_mib": 1024}
# FLUX.2 decodes in bfloat16, FLUX 3 in float32. ``tile_sides``: what a VAE falls back to, largest first, when a
# frame does not fit the device whole.
VAE_TILE_SIDES = (1024, 512, 256)
VAE_ACTIVATION = {
    FAMILY_FLUX2: {"activation_per_pixel": 4400, "tile_sides": VAE_TILE_SIDES},
    FAMILY_FLUX3: {"activation_per_pixel": 7400, "tile_sides": VAE_TILE_SIDES},
}
# The upsampler's vocabulary head costs 2.2 GiB per token step; ``vision_per_pixel`` is what reading a reference
# image adds.
UPSAMPLER_ACTIVATION = {"activation_mib": 3072, "vision_per_pixel": 300}
DEFAULT_CANVAS_PIXELS = 1024 * 1024


def shard_files(prefix: str, total: int) -> tuple[str, ...]:
    return tuple(f"{prefix}-{index:05d}-of-{total:05d}.safetensors" for index in range(1, total + 1))


def source(repo: str, revision: str, subfolder: str, files: tuple[str, ...]) -> dict[str, Any]:
    return {"repo": repo, "revision": revision, "subfolder": subfolder, "files": files}


TRANSFORMER_SHARDS = shard_files("diffusion_pytorch_model", 2)
SINGLE_TRANSFORMER_FILES = ("config.json", "diffusion_pytorch_model.safetensors")
SHARDED_TRANSFORMER_FILES = ("config.json", "diffusion_pytorch_model.safetensors.index.json", *TRANSFORMER_SHARDS)
QWEN3_4B_SHARDS = shard_files("model", 2)
QWEN3_8B_SHARDS = shard_files("model", 4)
QWEN3VL_4B_SHARDS = shard_files("model", 2)
QWEN3_4B_FILES = ("config.json", "generation_config.json", "model.safetensors.index.json", *QWEN3_4B_SHARDS)
QWEN3_8B_FILES = ("config.json", "generation_config.json", "model.safetensors.index.json", *QWEN3_8B_SHARDS)
# The FLUX 3 encoder directory doubles as its processor: tokenizer and preprocessor files live beside the weights.
QWEN3VL_4B_CONFIG_FILES = (
    "config.json", "generation_config.json", "preprocessor_config.json", "video_preprocessor_config.json",
    "tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt",
)
QWEN3VL_4B_OFFICIAL_CONFIG_FILES = (*QWEN3VL_4B_CONFIG_FILES, "chat_template.json", "LICENSE")
QWEN3VL_4B_OFFICIAL_FILES = (*QWEN3VL_4B_OFFICIAL_CONFIG_FILES, "model.safetensors.index.json", *QWEN3VL_4B_SHARDS)
QWEN3VL_4B_ABLITERATED_FILES = (
    *QWEN3VL_4B_CONFIG_FILES, "added_tokens.json", "special_tokens_map.json", "chat_template.jinja",
    "model.safetensors.index.json", *QWEN3VL_4B_SHARDS,
)
TOKENIZER_FILES = (
    "added_tokens.json", "chat_template.jinja", "merges.txt", "special_tokens_map.json",
    "tokenizer.json", "tokenizer_config.json", "vocab.json",
)
VAE_FILES = ("config.json", "diffusion_pytorch_model.safetensors")
SCHEDULER_FILES = ("scheduler_config.json",)
FLUX2_PIPELINE_INDEX_FILES = ("model_index.json", "LICENSE.md")
FLUX3_PIPELINE_INDEX_FILES = ("modular_model_index.json", "LICENSE.md", "NOTICE.md")
PUP_CONFIG_FILES = (
    "config.json", "generation_config.json", "preprocessor_config.json", "processor_config.json",
    "video_preprocessor_config.json", "system_prompts.json", "tokenizer.json", "tokenizer_config.json",
    "chat_template.jinja",
)
PUP_FILES = (*PUP_CONFIG_FILES, "model.safetensors")
PUP_ABLITERATED_FILES = (
    "config.json", "generation_config.json", "processor_config.json", "system_prompts.json",
    "tokenizer.json", "tokenizer_config.json", "chat_template.jinja",
    "model.safetensors.index.json", *shard_files("model", 4),
)
COMFY_FLUX2_TEXT_ENCODERS = "split_files/text_encoders"
COMFY_FLUX3_DIFFUSION_MODELS = "diffusion_models"
COMFY_FLUX3_TEXT_ENCODERS = "text_encoders"


def _text_encoder(
    *, variant: str, precision: str, model_type: str, keep_layers: int, size_gb: float,
    sources: tuple[dict[str, Any], ...], memory: tuple[int, int, int, int], quantization: str | None = None,
    license_name: str = APACHE_LICENSE,
) -> dict[str, Any]:
    spec: dict[str, Any] = {
        "kind": "text_encoder", "variant": variant, "precision": precision, "model_type": model_type,
        "format": FORMAT_SAFETENSORS if quantization is None else FORMAT_COMFY, "keep_layers": keep_layers,
        "size_gb": size_gb, "memory_plans": PLAN_LEVELS, "memory": stack_memory(*memory, **TEXT_ENCODER_ACTIVATION),
        "license": license_name, "sources": sources,
    }
    if quantization is not None:
        spec["quantization"] = quantization
    return spec


def _qwen3_encoders(
    prefix: str, *, keep_layers: int, size_gb: float, files: tuple[str, ...],
    memory: tuple[int, int, int, int], official: tuple[str, str], comfy: tuple[str, str],
    comfy_files: dict[str, tuple[str, float, tuple[int, int, int, int]]], abliterated: tuple[str, str],
) -> dict[str, dict[str, Any]]:
    """Official bf16 shards, Comfy-Org's mixed-precision files and the abliterated bf16 shards of one Qwen3 size."""
    repo, revision = official
    comfy_repo, comfy_revision = comfy
    ablated_repo, ablated_revision = abliterated
    components = {
        f"{prefix}-bf16": _text_encoder(
            variant=TEXT_ENCODER_OFFICIAL, precision="bf16", model_type="qwen3", keep_layers=keep_layers,
            size_gb=size_gb, memory=memory, sources=(source(repo, revision, "text_encoder", files),),
        ),
        f"{prefix}-abliterated-bf16": _text_encoder(
            variant=TEXT_ENCODER_ABLITERATED, precision="bf16", model_type="qwen3", keep_layers=keep_layers,
            size_gb=size_gb, memory=memory, sources=(source(ablated_repo, ablated_revision, "", files),),
        ),
    }
    for precision, (filename, comfy_size_gb, comfy_memory) in comfy_files.items():
        components[f"{prefix}-{precision}"] = _text_encoder(
            variant=TEXT_ENCODER_OFFICIAL, precision=precision, model_type="qwen3", keep_layers=keep_layers,
            size_gb=comfy_size_gb, memory=comfy_memory,
            quantization=QUANT_FP8_MIXED if precision == "fp8" else QUANT_FP4_MIXED,
            sources=(
                source(comfy_repo, comfy_revision, COMFY_FLUX2_TEXT_ENCODERS, (filename,)),
                source(repo, revision, "text_encoder", ("config.json",)),
            ),
        )
    return components


def _flux2_transformer(component_id: str, *, repo: str, revision: str, size: str, files: tuple[str, ...], size_gb: float, license_name: str, memory: tuple[int, int, int, int]) -> dict[str, dict[str, Any]]:
    return {
        f"{component_id}-bf16": {
            "kind": "transformer", "family": FAMILY_FLUX2, "size": size, "license": license_name, "precision": "bf16",
            "format": FORMAT_SAFETENSORS, "size_gb": size_gb,
            "memory_plans": PLAN_LEVELS, "memory": stack_memory(*memory, **TRANSFORMER_ACTIVATION[FAMILY_FLUX2]),
            "sources": (source(repo, revision, "transformer", files),),
        },
    }


def _flux3_transformer(name: str, *, repo: str, revision: str, trunk_mib: int) -> dict[str, dict[str, Any]]:
    """Official bf16 shards plus BFL's comfy-kitchen INT8 ConvRot and NVFP4 files of one FLUX 3 workflow."""
    common = {
        "kind": "transformer", "family": FAMILY_FLUX3, "size": "5.6b", "license": FLUX_KOMMUNITY_LICENSE,
        "memory_plans": PLAN_LEVELS,
    }
    components = {
        f"transformer-flux3-{name}-bf16": {
            **common, "precision": "bf16", "format": FORMAT_SAFETENSORS, "size_gb": 11.1,
            "memory": stack_memory(trunk_mib, 43, 235, 10063, **TRANSFORMER_ACTIVATION[FAMILY_FLUX3]),
            "sources": (source(repo, revision, "transformer", SHARDED_TRANSFORMER_FILES),),
        },
    }
    for precision, quantization, filename, size_gb, stack in (
        ("int8", QUANT_INT8, f"flux3-image-{name}-int8-convrot.safetensors", 5.8, (43, 118, 5037)),
        ("nvfp4", QUANT_NVFP4, f"flux3-image-{name}-nvfp4.safetensors", 5.3, (43, 235, 4512)),
    ):
        components[f"transformer-flux3-{name}-{precision}"] = {
            **common, "precision": precision, "format": FORMAT_COMFY, "quantization": quantization, "size_gb": size_gb,
            "memory": stack_memory(trunk_mib, *stack, **TRANSFORMER_ACTIVATION[FAMILY_FLUX3]),
            "sources": (
                source(F3_COMFY_REPO, F3_COMFY_REVISION, COMFY_FLUX3_DIFFUSION_MODELS, (filename,)),
                source(repo, revision, "transformer", ("config.json",)),
            ),
        }
    return components


def _prompt_upsampler(variant: str, precision: str, *, fmt: str, size_gb: float, sources: tuple[dict[str, Any], ...], mib: int, quantization: str | None = None) -> dict[str, Any]:
    spec: dict[str, Any] = {
        "kind": "prompt_upsampler", "variant": variant, "precision": precision, "format": fmt, "size_gb": size_gb,
        "license": APACHE_LICENSE, "memory_plans": WHOLE_PLANS, "memory": {"mib": mib, **UPSAMPLER_ACTIVATION},
        "sources": sources,
    }
    if quantization is not None:
        spec["quantization"] = quantization
    return spec


# A component is complete when every declared file exists; the loader reads its ``.safetensors`` files.
# ``memory`` holds loaded sizes in MiB as ``scripts/validate_memory_manifest.py --print`` reports them.
COMPONENTS: dict[str, dict[str, Any]] = {
    **_flux2_transformer("transformer-flux2-klein-4b", repo=K4_REPO, revision=K4_REVISION, size="4b", files=SINGLE_TRANSFORMER_FILES, size_gb=7.8, license_name=APACHE_LICENSE, memory=(372, 25, 469, 7021)),
    **_flux2_transformer("transformer-flux2-klein-base-4b", repo=K4B_REPO, revision=K4B_REVISION, size="4b", files=SINGLE_TRANSFORMER_FILES, size_gb=7.8, license_name=APACHE_LICENSE, memory=(372, 25, 469, 7021)),
    **_flux2_transformer("transformer-flux2-klein-9b", repo=K9_REPO, revision=K9_REVISION, size="9b", files=SHARDED_TRANSFORMER_FILES, size_gb=18.2, license_name=FLUX_NON_COMMERCIAL_LICENSE, memory=(676, 32, 833, 16641)),
    **_flux2_transformer("transformer-flux2-klein-base-9b", repo=K9B_REPO, revision=K9B_REVISION, size="9b", files=SHARDED_TRANSFORMER_FILES, size_gb=18.2, license_name=FLUX_NON_COMMERCIAL_LICENSE, memory=(676, 32, 833, 16641)),
    **_flux3_transformer("klein", repo=F3_REPO, revision=F3_REVISION, trunk_mib=522),
    **_flux3_transformer("klein-base", repo=F3B_REPO, revision=F3B_REVISION, trunk_mib=502),
    **_qwen3_encoders(
        "text_encoder-qwen3-4b", keep_layers=FLUX2_TEXT_ENCODER_KEEP_LAYERS, size_gb=8.0,
        files=QWEN3_4B_FILES, memory=(742, 28, 193, 5391), official=(K4_REPO, K4_REVISION),
        comfy=(COMFY_K4_REPO, COMFY_K4_REVISION),
        comfy_files={"fp4": ("qwen_3_4b_fp4_flux2.safetensors", 3.9, (742, 28, 167, 2262))},
        abliterated=(QWEN3_4B_ABLITERATED_REPO, QWEN3_4B_ABLITERATED_REVISION),
    ),
    **_qwen3_encoders(
        "text_encoder-qwen3-8b", keep_layers=FLUX2_TEXT_ENCODER_KEEP_LAYERS, size_gb=16.4,
        files=QWEN3_8B_FILES, memory=(1188, 28, 369, 10305), official=(K9_REPO, K9_REVISION),
        comfy=(COMFY_K9_REPO, COMFY_K9_REVISION),
        comfy_files={
            "fp8": ("qwen_3_8b_fp8mixed.safetensors", 8.7, (1188, 28, 329, 6228)),
            "fp4": ("qwen_3_8b_fp4mixed.safetensors", 6.8, (1188, 28, 313, 4473)),
        },
        abliterated=(QWEN3_8B_ABLITERATED_REPO, QWEN3_8B_ABLITERATED_REVISION),
    ),
    "text_encoder-qwen3vl-4b-bf16": _text_encoder(
        variant=TEXT_ENCODER_OFFICIAL, precision="bf16", model_type="qwen3_vl", keep_layers=FLUX3_TEXT_ENCODER_KEEP_LAYERS,
        size_gb=8.9, memory=(742, 33, 193, 6353),
        sources=(source(F3_REPO, F3_REVISION, "text_encoder", QWEN3VL_4B_OFFICIAL_FILES),),
    ),
    "text_encoder-qwen3vl-4b-int8": _text_encoder(
        variant=TEXT_ENCODER_OFFICIAL, precision="int8", model_type="qwen3_vl", keep_layers=FLUX3_TEXT_ENCODER_KEEP_LAYERS,
        size_gb=4.9, quantization=QUANT_INT8, memory=(742, 33, 97, 3181),
        sources=(
            source(F3_COMFY_REPO, F3_COMFY_REVISION, COMFY_FLUX3_TEXT_ENCODERS, ("qwen3vl_4b_int8_convrot.safetensors",)),
            source(F3_REPO, F3_REVISION, "text_encoder", QWEN3VL_4B_OFFICIAL_CONFIG_FILES),
        ),
    ),
    "text_encoder-qwen3vl-4b-abliterated-bf16": _text_encoder(
        variant=TEXT_ENCODER_ABLITERATED, precision="bf16", model_type="qwen3_vl", keep_layers=FLUX3_TEXT_ENCODER_KEEP_LAYERS,
        size_gb=8.9, memory=(742, 33, 193, 6353),
        sources=(source(QWEN3VL_4B_ABLITERATED_REPO, QWEN3VL_4B_ABLITERATED_REVISION, "", QWEN3VL_4B_ABLITERATED_FILES),),
    ),
    "tokenizer-flux2": {
        "kind": "tokenizer", "format": FORMAT_DIFFUSERS, "license": APACHE_LICENSE,
        "sources": (source(K4_REPO, K4_REVISION, "tokenizer", TOKENIZER_FILES),),
    },
    "vae-flux2": {
        "kind": "vae", "format": FORMAT_SAFETENSORS, "size_gb": 0.2, "license": APACHE_LICENSE,
        "memory_plans": WHOLE_PLANS, "memory": {"mib": 161, **VAE_ACTIVATION[FAMILY_FLUX2]},
        "sources": (source(K4_REPO, K4_REVISION, "vae", VAE_FILES),),
    },
    # A complete VAE in the FLUX.2 latent space with a far cheaper decoder.
    "vae-flux2-small-decoder": {
        "kind": "vae", "format": FORMAT_SAFETENSORS, "size_gb": 0.3, "license": APACHE_LICENSE,
        "memory_plans": WHOLE_PLANS, "memory": {"mib": 119, **VAE_ACTIVATION[FAMILY_FLUX2]},
        "sources": (source(SMALL_DECODER_REPO, SMALL_DECODER_REVISION, "", VAE_FILES),),
    },
    "scheduler-flux2": {
        "kind": "scheduler", "format": FORMAT_DIFFUSERS, "license": APACHE_LICENSE,
        "sources": (source(K4_REPO, K4_REVISION, "scheduler", SCHEDULER_FILES),),
    },
    "pipeline-index-flux2-klein": {
        "kind": "pipeline_index", "format": FORMAT_DIFFUSERS, "license": APACHE_LICENSE,
        "sources": (source(K4_REPO, K4_REVISION, "", FLUX2_PIPELINE_INDEX_FILES),),
    },
    "pipeline-index-flux2-klein-base": {
        "kind": "pipeline_index", "format": FORMAT_DIFFUSERS, "license": APACHE_LICENSE,
        "sources": (source(K4B_REPO, K4B_REVISION, "", FLUX2_PIPELINE_INDEX_FILES),),
    },
    "vae-flux3": {
        "kind": "vae", "format": FORMAT_SAFETENSORS, "size_gb": 0.4, "license": FLUX_KOMMUNITY_LICENSE,
        "memory_plans": WHOLE_PLANS, "memory": {"mib": 321, **VAE_ACTIVATION[FAMILY_FLUX3]},
        "sources": (source(F3_REPO, F3_REVISION, "vae", VAE_FILES),),
    },
    "pipeline-index-flux3-klein": {
        "kind": "pipeline_index", "format": FORMAT_DIFFUSERS, "license": FLUX_KOMMUNITY_LICENSE,
        "sources": (source(F3_REPO, F3_REVISION, "", FLUX3_PIPELINE_INDEX_FILES),),
    },
    "pipeline-index-flux3-klein-base": {
        "kind": "pipeline_index", "format": FORMAT_DIFFUSERS, "license": FLUX_KOMMUNITY_LICENSE,
        "sources": (source(F3B_REPO, F3B_REVISION, "", FLUX3_PIPELINE_INDEX_FILES),),
    },
    # The FLUX 3 prompt upsampler is a complete Qwen3.5-9B (vision tower and lm_head included).
    "prompt_upsampler-flux3-pup-bf16": _prompt_upsampler(
        PROMPT_ENHANCER_OFFICIAL, "bf16", fmt=FORMAT_SAFETENSORS, size_gb=18.8, mib=17948,
        sources=(source(PUP_REPO, PUP_REVISION, "", PUP_FILES),),
    ),
    "prompt_upsampler-flux3-pup-int8": _prompt_upsampler(
        PROMPT_ENHANCER_OFFICIAL, "int8", fmt=FORMAT_COMFY, size_gb=9.8, quantization=QUANT_INT8, mib=10002,
        sources=(
            source(F3_COMFY_REPO, F3_COMFY_REVISION, COMFY_FLUX3_TEXT_ENCODERS, ("qwen3.5_9b_flux3_prompt_upsampler_int8_convrot.safetensors",)),
            source(PUP_REPO, PUP_REVISION, "", PUP_CONFIG_FILES),
        ),
    ),
    "prompt_upsampler-flux3-pup-w4a8": _prompt_upsampler(
        PROMPT_ENHANCER_OFFICIAL, "w4a8", fmt=FORMAT_COMFY, size_gb=6.7, quantization=QUANT_W4A8, mib=7118,
        sources=(
            source(F3_COMFY_REPO, F3_COMFY_REVISION, COMFY_FLUX3_TEXT_ENCODERS, ("qwen3.5_9b_flux3_prompt_upsampler_w4a8.safetensors",)),
            source(PUP_REPO, PUP_REVISION, "", PUP_CONFIG_FILES),
        ),
    ),
    "prompt_upsampler-flux3-pup-abliterated-bf16": _prompt_upsampler(
        PROMPT_ENHANCER_ABLITERATED, "bf16", fmt=FORMAT_SAFETENSORS, size_gb=18.8, mib=17948,
        sources=(source(PUP_ABLITERATED_REPO, PUP_ABLITERATED_REVISION, "", PUP_ABLITERATED_FILES),),
    ),
}
for _spec in COMPONENTS.values():
    if any(item["repo"] in GATED_REPOS for item in _spec["sources"]):
        _spec["gated"] = True

# Component option rows, in order of preference: the first row of a slot is its default.
# FLUX.2 has no published quantized DiT.
TRANSFORMER_PRECISIONS = {FAMILY_FLUX2: ("bf16",), FAMILY_FLUX3: ("bf16", "int8", "nvfp4")}
# Abliterated encoders are published as bf16 only.
TEXT_ENCODER_CHOICES = {
    WORKFLOW_FLUX2_4B: (
        (TEXT_ENCODER_OFFICIAL, "bf16", ("text_encoder-qwen3-4b-bf16",)),
        (TEXT_ENCODER_OFFICIAL, "fp4", ("text_encoder-qwen3-4b-fp4",)),
        (TEXT_ENCODER_ABLITERATED, "bf16", ("text_encoder-qwen3-4b-abliterated-bf16",)),
    ),
    WORKFLOW_FLUX2_9B: (
        (TEXT_ENCODER_OFFICIAL, "bf16", ("text_encoder-qwen3-8b-bf16",)),
        (TEXT_ENCODER_OFFICIAL, "fp8", ("text_encoder-qwen3-8b-fp8",)),
        (TEXT_ENCODER_OFFICIAL, "fp4", ("text_encoder-qwen3-8b-fp4",)),
        (TEXT_ENCODER_ABLITERATED, "bf16", ("text_encoder-qwen3-8b-abliterated-bf16",)),
    ),
    WORKFLOW_FLUX3: (
        (TEXT_ENCODER_OFFICIAL, "bf16", ("text_encoder-qwen3vl-4b-bf16",)),
        (TEXT_ENCODER_OFFICIAL, "int8", ("text_encoder-qwen3vl-4b-int8",)),
        (TEXT_ENCODER_ABLITERATED, "bf16", ("text_encoder-qwen3vl-4b-abliterated-bf16",)),
    ),
}
VAE_CHOICES = {
    FAMILY_FLUX2: ((VAE_DECODER_FULL, ("vae-flux2",)), (VAE_DECODER_SMALL, ("vae-flux2-small-decoder",))),
    FAMILY_FLUX3: ((VAE_DECODER_FULL, ("vae-flux3",)),),
}
# Only FLUX 3 has a prompt upsampler; its abliterated derivative is published as bf16 only.
PROMPT_ENHANCER_CHOICES = {
    FAMILY_FLUX2: ((PROMPT_ENHANCER_OFF, None, ()),),
    FAMILY_FLUX3: (
        (PROMPT_ENHANCER_OFF, None, ()),
        (PROMPT_ENHANCER_OFFICIAL, "int8", ("prompt_upsampler-flux3-pup-int8",)),
        (PROMPT_ENHANCER_OFFICIAL, "w4a8", ("prompt_upsampler-flux3-pup-w4a8",)),
        (PROMPT_ENHANCER_OFFICIAL, "bf16", ("prompt_upsampler-flux3-pup-bf16",)),
        (PROMPT_ENHANCER_ABLITERATED, "bf16", ("prompt_upsampler-flux3-pup-abliterated-bf16",)),
    ),
}
# Components every selection of a family uses, besides the model's own pipeline index.
FAMILY_COMPONENTS = {FAMILY_FLUX2: ("tokenizer-flux2", "scheduler-flux2"), FAMILY_FLUX3: ()}
WORKFLOW_LICENSES = {
    WORKFLOW_FLUX2_4B: APACHE_LICENSE, WORKFLOW_FLUX2_9B: FLUX_NON_COMMERCIAL_LICENSE,
    WORKFLOW_FLUX3: FLUX_KOMMUNITY_LICENSE,
}
# (family, distilled) -> (default steps, default guidance scale).
SAMPLER_DEFAULTS = {
    (FAMILY_FLUX2, True): (FLUX2_DISTILLED_STEPS, None),
    (FAMILY_FLUX2, False): (FLUX2_BASE_DEFAULT_STEPS, FLUX2_BASE_DEFAULT_GUIDANCE),
    (FAMILY_FLUX3, True): (FLUX3_DISTILLED_DEFAULT_STEPS, None),
    (FAMILY_FLUX3, False): (FLUX3_BASE_DEFAULT_STEPS, FLUX3_BASE_DEFAULT_GUIDANCE),
}

FLUX2_CAPABILITIES = ("text_to_image", "image_editing", "multi_reference_editing", "style_lora")
FLUX3_CAPABILITIES = (*FLUX2_CAPABILITIES, "layout_boxes")
# Only undistilled FLUX 3 models encode a negative prompt; FLUX.2 base guides against a fixed empty one.
CAPABILITY_NEGATIVE_PROMPT = "negative_prompt"
SUPPORTED_MODES = ("text_to_image", "image_edit")


def request_activations(components: Mapping[str, str], *, pixels: int, reference_pixels: Sequence[int], frame_pixels: int) -> dict[str, int]:
    """Activation estimate, in bytes, of each pipeline unit (the selected ``components`` by role) for one request.

    ``reference_pixels`` are the reference images as the pipeline keeps them; ``frame_pixels`` is
    what the VAE works on at a time (a tile when the canvas does not fit the device).
    """
    transformer, text_encoder, vae = (
        COMPONENTS[components[role]]["memory"] for role in ("transformer", "text_encoder", "vae")
    )
    return {
        "text_encoder": text_encoder["activation_mib"] * MIB,
        "transformer": transformer["activation_per_pixel"] * (pixels + sum(reference_pixels)),
        "vae": vae["activation_per_pixel"] * frame_pixels,
    }


def upsampler_activation(component_id: str, vision_pixels: int) -> int:
    """Activation estimate, in bytes, of a prompt upsampler reading ``vision_pixels`` of reference images."""
    memory = COMPONENTS[component_id]["memory"]
    return memory["activation_mib"] * MIB + memory["vision_per_pixel"] * vision_pixels


def declared_units(components: Mapping[str, str], *, tiled: bool = True) -> list[Unit]:
    """Units of a default text-to-image request as the manifest declares them, in pipeline order.

    ``tiled`` counts the VAE at its smallest tile, the least the components need; otherwise it decodes the canvas whole.
    """
    side = min(COMPONENTS[components["vae"]]["memory"]["tile_sides"])
    activations = request_activations(
        components, pixels=DEFAULT_CANVAS_PIXELS, reference_pixels=(),
        frame_pixels=side * side if tiled else DEFAULT_CANVAS_PIXELS,
    )
    units = []
    if "prompt_upsampler" in components:
        upsampler = components["prompt_upsampler"]
        units.append(declared_unit(
            "prompt_upsampler", UNIT_DEMANDS["prompt_upsampler"], COMPONENTS[upsampler], upsampler_activation(upsampler, 0),
        ))
    for role in ("text_encoder", "transformer", "vae"):
        units.append(declared_unit(role, UNIT_DEMANDS[role], COMPONENTS[components[role]], activations[role]))
    return units


def model_entry(*, model_id: str, workflow: str, distilled: bool) -> dict[str, object]:
    family = FAMILY_FLUX3 if workflow == WORKFLOW_FLUX3 else FAMILY_FLUX2
    license_name = WORKFLOW_LICENSES[workflow]
    default_steps, default_guidance = SAMPLER_DEFAULTS[family, distilled]
    capabilities = FLUX2_CAPABILITIES if family == FAMILY_FLUX2 else FLUX3_CAPABILITIES
    if family == FAMILY_FLUX3 and not distilled:
        capabilities = (*capabilities, CAPABILITY_NEGATIVE_PROMPT)
    spec: dict[str, object] = {
        "id": model_id,
        "status": "implemented",
        "family": family,
        "workflow": workflow,
        "distilled": distilled,
        "components": (*FAMILY_COMPONENTS[family], f"pipeline-index-{family}-klein{'' if distilled else '-base'}"),
        "component_options": {
            # A transformer component is named after its model.
            "transformer": {
                "parameters": ("model_precision",),
                "choices": tuple(
                    (precision, (f"transformer-{model_id}-{precision}",)) for precision in TRANSFORMER_PRECISIONS[family]
                ),
            },
            "text_encoder": {
                "parameters": ("text_encoder", "text_encoder_precision"), "choices": TEXT_ENCODER_CHOICES[workflow],
            },
            "vae": {"parameters": ("vae_decoder",), "choices": VAE_CHOICES[family]},
            "prompt_enhancer": {
                "parameters": ("prompt_enhancer", "prompt_enhancer_precision"), "choices": PROMPT_ENHANCER_CHOICES[family],
            },
        },
        "license": license_name,
        "license_source": LICENSE_SOURCES[license_name],
        "commercial_use": license_name == APACHE_LICENSE,
        "capabilities": capabilities,
        "supported_modes": SUPPORTED_MODES,
        "default_steps": default_steps,
        "default_guidance_scale": default_guidance,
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
    model_entry(model_id="flux2-klein-4b", workflow=WORKFLOW_FLUX2_4B, distilled=True),
    model_entry(model_id="flux2-klein-9b", workflow=WORKFLOW_FLUX2_9B, distilled=True),
    model_entry(model_id="flux2-klein-base-4b", workflow=WORKFLOW_FLUX2_4B, distilled=False),
    model_entry(model_id="flux2-klein-base-9b", workflow=WORKFLOW_FLUX2_9B, distilled=False),
    model_entry(model_id="flux3-klein", workflow=WORKFLOW_FLUX3, distilled=True),
    model_entry(model_id="flux3-klein-base", workflow=WORKFLOW_FLUX3, distilled=False),
)
SUPPORTED_MODEL_IDS = tuple(str(item["id"]) for item in SUPPORTED_MODELS)
MODELS_BY_ID = {str(item["id"]): item for item in SUPPORTED_MODELS}
DEFAULT_MODEL = "flux2-klein-4b"
DEFAULT_MODELS_BY_FAMILY = {FAMILY_FLUX2: DEFAULT_MODEL, FAMILY_FLUX3: "flux3-klein"}
SUPPORTED_COMPONENTS = tuple({"id": name, **spec} for name, spec in COMPONENTS.items())
COMPONENT_OPTION_KEYS = option_keys(SUPPORTED_MODELS)

LORA_CATEGORIES = ("style", "character", "concept", "effect")
COMPOSABLE_STACK_LIMIT = 4
# No builtin LoRAs yet: FLUX adapters are registered or imported by the user.
LORAS: tuple[LoraRecord, ...] = ()

SERVER = {
    "protocol": "image-generation-v1",
    "supports_sessions": False,
    "supports_generation_cancellation": True,
    "default_concurrency": 1,
    "transport_scope": "local-filesystem",
}
FEATURES = {
    "supports_guidance_scale": True,
    "supports_inference_steps": True,
    "supports_seed": True,
    "supports_lora": True,
    "supports_reference_images": True,
    "supports_transparent_background": False,
    "supports_editing": True,
    "supports_batch_editing": False,
    "supports_edit_mask": False,
    "supports_callback": False,
    "supports_batch_submit": False,
    # Family-dependent: see each model's ``capabilities`` for layout_boxes / negative_prompt and its
    # ``component_options`` for the prompt enhancer.
    "supports_negative_prompt": True,
    "supports_edit_bbox": True,
    "supports_prompt_enhancer": True,
    "max_boxes": MAX_BOXES,
    "supported_modes": SUPPORTED_MODES,
    "supported_aspect_ratios": ASPECT_RATIOS,
    "supported_resolution_tiers": RESOLUTION_TIERS,
    "max_edit_input_images": MAX_REFERENCE_IMAGES,
    "composable_lora_limit": COMPOSABLE_STACK_LIMIT,
    "distilled_models_fix_sampler": True,
}

PROVIDERS = (
    {
        "kind": KIND,
        "provider": PROVIDER,
        "default_model": DEFAULT_MODEL,
        "sampler": {
            "kind": "model",
            "default_models_by_family": DEFAULT_MODELS_BY_FAMILY,
            FAMILY_FLUX2: {
                "distilled_steps": FLUX2_DISTILLED_STEPS, "base_default_steps": FLUX2_BASE_DEFAULT_STEPS,
                "base_default_guidance_scale": FLUX2_BASE_DEFAULT_GUIDANCE,
            },
            FAMILY_FLUX3: {
                "distilled_default_steps": FLUX3_DISTILLED_DEFAULT_STEPS,
                "distilled_step_range": FLUX3_DISTILLED_STEP_RANGE, "base_default_steps": FLUX3_BASE_DEFAULT_STEPS,
                "base_default_guidance_scale": FLUX3_BASE_DEFAULT_GUIDANCE,
            },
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
    "APACHE_LICENSE", "ASPECT_RATIOS", "CANVAS_MULTIPLE", "CAPABILITY_NEGATIVE_PROMPT",
    "COMFY_K4_REPO", "COMFY_K4_REVISION", "COMFY_K9_REPO", "COMFY_K9_REVISION", "COMPONENTS",
    "COMPONENT_OPTION_KEYS", "COMPOSABLE_STACK_LIMIT", "DEFAULT_CANVAS_PIXELS", "DEFAULT_MODEL",
    "DEFAULT_MODELS_BY_FAMILY", "DEFAULT_RESOLUTION_TIER",
    "F3B_REPO", "F3B_REVISION", "F3_COMFY_REPO", "F3_COMFY_REVISION", "F3_REPO", "F3_REVISION", "FAMILIES",
    "FAMILY_COMPONENTS", "FAMILY_FLUX2", "FAMILY_FLUX3", "FEATURES", "FLUX2_BASE_DEFAULT_GUIDANCE",
    "FLUX2_BASE_DEFAULT_STEPS", "FLUX2_DISTILLED_STEPS", "FLUX2_TEXT_ENCODER_KEEP_LAYERS",
    "FLUX2_TEXT_ENCODER_OUT_LAYERS", "FLUX3_BASE_DEFAULT_GUIDANCE", "FLUX3_BASE_DEFAULT_STEPS",
    "FLUX3_DISTILLED_DEFAULT_STEPS", "FLUX3_DISTILLED_STEP_RANGE", "FLUX3_TEXT_ENCODER_KEEP_LAYERS",
    "FLUX3_TEXT_ENCODER_OUT_LAYERS", "FLUX_KOMMUNITY_LICENSE", "FLUX_NON_COMMERCIAL_LICENSE",
    "FORMAT_COMFY", "FORMAT_DIFFUSERS", "FORMAT_SAFETENSORS", "GATED_REPOS", "K4B_REPO",
    "K4B_REVISION", "K4_REPO", "K4_REVISION", "K9B_REPO", "K9B_REVISION", "K9_REPO", "K9_REVISION", "KIND",
    "LORAS", "LORA_CATEGORIES", "MAX_BOXES", "MAX_REFERENCE_IMAGES", "MODELS_BY_ID",
    "PROMPT_ENHANCER_ABLITERATED", "PROMPT_ENHANCER_CHOICES", "PROMPT_ENHANCER_OFF", "PROMPT_ENHANCER_OFFICIAL",
    "PROVIDER", "PROVIDERS", "PROVIDER_NAMES", "PUP_ABLITERATED_REPO",
    "PUP_ABLITERATED_REVISION", "PUP_REPO", "PUP_REVISION", "QUANT_FP4_MIXED", "QUANT_FP8_MIXED", "QUANT_INT8",
    "QUANT_NVFP4", "QUANT_W4A8", "RESOLUTION_TIERS", "SAMPLER_DEFAULTS", "SMALL_DECODER_REPO",
    "SMALL_DECODER_REVISION", "SUPPORTED_COMPONENTS", "SUPPORTED_MODELS", "SUPPORTED_MODEL_IDS",
    "TEXT_ENCODER_ABLITERATED", "TEXT_ENCODER_CHOICES", "TEXT_ENCODER_OFFICIAL", "TRANSFORMER_PRECISIONS",
    "UNIT_DEMANDS", "VAE_CHOICES", "VAE_DECODER_FULL", "VAE_DECODER_SMALL", "WHOLE_PLANS", "WORKFLOWS",
    "WORKFLOW_FLUX2_4B", "WORKFLOW_FLUX2_9B", "WORKFLOW_FLUX3", "WORKFLOW_LICENSES", "component_catalog",
    "declared_units", "loras_dir", "model_entry", "model_scan_rules", "request_activations", "shard_files",
    "source", "upsampler_activation",
]

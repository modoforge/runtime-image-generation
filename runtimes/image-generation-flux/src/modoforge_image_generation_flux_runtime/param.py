"""CLI parameter and command declarations for the FLUX runtime."""

from __future__ import annotations

from modoforge_runtime_common.memory_env import SHARED_GPU_MEMORY_PARAM
from modoforge_runtime_common.memory_plan import MEMORY_PLANS
from modoforge_runtime_common.params import ParamSpec
from modoforge_runtime_common.runtime import CommandParameter, CommandSpec
from modoforge_runtime_protocol.components import option_choices

from modoforge_image_generation_flux_runtime.manifest import (
    ASPECT_RATIOS,
    DEFAULT_MODEL,
    KIND,
    PROVIDER,
    PROVIDER_NAMES,
    RESOLUTION_TIERS,
    SUPPORTED_MODEL_IDS,
    SUPPORTED_MODELS,
)

PARAMS = {
    "provider": ParamSpec(
        key="provider",
        description="runtime provider name",
        example=PROVIDER,
        default=PROVIDER,
        choices=PROVIDER_NAMES,
        request_sources=("top.provider",),
    ),
    "model": ParamSpec(
        key="model",
        description=(
            "model identifier; flux2-* models run FLUX.2 [klein], flux3-* models run FLUX 3 Image Klein, "
            "the distilled (non-base) models fix the sampler"
        ),
        example=DEFAULT_MODEL,
        default=DEFAULT_MODEL,
        choices=SUPPORTED_MODEL_IDS,
        request_sources=("top.model",),
        provider_arg="model",
    ),
    # Component options: an omitted one takes the model's first choice that fits the options given before it.
    "model-precision": ParamSpec(
        key="model-precision",
        description="weight precision of the transformer; quantized files exist for the flux3-* models only",
        example="int8",
        choices=option_choices(SUPPORTED_MODELS, "model_precision"),
        request_sources=("load_options.model_precision",),
    ),
    "text-encoder": ParamSpec(
        key="text-encoder",
        description="text encoder: official, or abliterated (its refusal-ablated derivative)",
        example="abliterated",
        choices=option_choices(SUPPORTED_MODELS, "text_encoder"),
        request_sources=("load_options.text_encoder",),
    ),
    "text-encoder-precision": ParamSpec(
        key="text-encoder-precision",
        description=(
            "weight precision of the text encoder: fp4 and fp8 for the flux2-* models (fp8 for 9b only), "
            "int8 for the flux3-* models; the abliterated encoders are bf16 only"
        ),
        example="fp4",
        choices=option_choices(SUPPORTED_MODELS, "text_encoder_precision"),
        request_sources=("load_options.text_encoder_precision",),
    ),
    "device": ParamSpec(
        key="device",
        description="CUDA execution device, such as cuda or cuda:0",
        example="cuda:0",
        default="cuda",
        request_sources=("load_options.device", "top.device"),
        provider_arg="device",
    ),
    "memory-plan": ParamSpec(
        key="memory-plan",
        description=(
            "device residency: components load on first use and share the device by phase; auto degrades "
            "as far as the device needs (idle components give room, then the transformer streams its last "
            "blocks), resident requires everything to stay loaded, staged allows components to take turns, "
            "streamed also allows transformer streaming; a named plan fails when the device needs a slower one"
        ),
        example="streamed",
        default="auto",
        choices=MEMORY_PLANS,
        request_sources=("load_options.memory_plan",),
        provider_arg="memory_plan",
    ),
    "shared-gpu-memory": SHARED_GPU_MEMORY_PARAM,
    "vae-decoder": ParamSpec(
        key="vae-decoder",
        description="VAE: full, or the Apache-2.0 FLUX.2 small decoder (1.4x faster, less VRAM); flux2-* models only",
        example="small",
        choices=option_choices(SUPPORTED_MODELS, "vae_decoder"),
        request_sources=("load_options.vae_decoder",),
    ),
    "prompt-enhancer": ParamSpec(
        key="prompt-enhancer",
        description=(
            "flux3-* caption expansion: off passes the prompt as a finished caption; official loads the prompt "
            "upsampler, abliterated its refusal-ablated derivative, before each generation and releases it after"
        ),
        example="official",
        choices=option_choices(SUPPORTED_MODELS, "prompt_enhancer"),
        request_sources=("load_options.prompt_enhancer",),
    ),
    "prompt-enhancer-precision": ParamSpec(
        key="prompt-enhancer-precision",
        description=(
            "weight precision of the prompt upsampler; needs --prompt-enhancer other than off, "
            "the abliterated one is bf16 only"
        ),
        example="w4a8",
        choices=option_choices(SUPPORTED_MODELS, "prompt_enhancer_precision"),
        request_sources=("load_options.prompt_enhancer_precision",),
    ),
    "lora": ParamSpec(
        key="lora",
        description="composable LoRA as id or id:scale; repeatable, applied in order",
        example="my-style:0.8",
        action="append",
        request_sources=("modoforge.loras", "top.loras"),
        provider_arg="loras",
    ),
    "prompt": ParamSpec(
        key="prompt",
        description="generation prompt, or the edit instruction when references are given",
        example="A red fox in a snow-covered forest clearing at golden hour",
        request_sources=("top.prompt",),
        provider_arg="prompt",
    ),
    "negative-prompt": ParamSpec(
        key="negative-prompt",
        description="negative prompt; flux3-klein-base only",
        example="blurry, oversaturated",
        request_sources=("top.negative_prompt",),
        provider_arg="negative_prompt",
    ),
    "reference": ParamSpec(
        key="reference",
        description="ordered reference image path for editing or composition; repeatable, at most 10",
        example="/abs/subject.png",
        action="append",
        path_like_file=True,
        request_sources=("top.images",),
        provider_arg="references",
    ),
    "box": ParamSpec(
        key="box",
        description=(
            "flux3-* layout box as JSON with id, desc and bbox [top, left, bottom, right] in 0-1, "
            "or from/src_bbox/tgt_bbox for edits; repeatable, needs --prompt-enhancer other than off"
        ),
        example='{"id": "fox", "desc": "a red fox", "bbox": [0.2, 0.1, 0.9, 0.6]}',
        action="append",
        request_sources=("modoforge.boxes",),
        provider_arg="boxes",
    ),
    "width": ParamSpec(
        key="width",
        description="canvas width in pixels, a multiple of 16; pass with --height",
        example=1024,
        type=int,
        request_sources=("top.width", "modoforge.width"),
        provider_arg="width",
    ),
    "height": ParamSpec(
        key="height",
        description="canvas height in pixels, a multiple of 16; pass with --width",
        example=1024,
        type=int,
        request_sources=("top.height", "modoforge.height"),
        provider_arg="height",
    ),
    "aspect-ratio": ParamSpec(
        key="aspect-ratio",
        description="canvas aspect ratio preset; combined with --resolution-tier when no explicit size is given",
        example="16:9",
        choices=ASPECT_RATIOS,
        request_sources=("top.aspect_ratio",),
        provider_arg="aspect_ratio",
    ),
    "resolution-tier": ParamSpec(
        key="resolution-tier",
        description="canvas scale: 1K (1024 side, the native resolution) or 2K (2048 side)",
        example="1K",
        choices=RESOLUTION_TIERS,
        request_sources=("top.resolution_tier",),
        provider_arg="resolution_tier",
    ),
    "seed": ParamSpec(
        key="seed",
        description="random seed; omit for a random draw",
        example=42,
        type=int,
        request_sources=("top.seed", "modoforge.seed"),
        provider_arg="seed",
    ),
    "num-inference-steps": ParamSpec(
        key="num-inference-steps",
        description=(
            "denoising steps: base models default to 50; FLUX.2 distilled models fix 4; "
            "the FLUX 3 distilled model defaults to 16 and accepts 4-16"
        ),
        example=50,
        type=int,
        request_sources=("modoforge.num_inference_steps",),
        provider_arg="num_inference_steps",
    ),
    "guidance-scale": ParamSpec(
        key="guidance-scale",
        description="classifier-free guidance scale for base models (FLUX.2 default 4.0, FLUX 3 default 3.5)",
        example=4.0,
        type=float,
        request_sources=("modoforge.guidance_scale",),
        provider_arg="guidance_scale",
    ),
    "output": ParamSpec(
        key="output",
        description="absolute output image path",
        example="/abs/output.png",
        request_sources=("top.output",),
        provider_arg="output",
    ),
    "result-json": ParamSpec(
        key="result-json",
        description="optional path where result JSON will be written",
        example="/abs/result.json",
        request_sources=("top.result_json",),
    ),
}

_PROVIDERS = ((KIND, PROVIDER),)
COMPONENT_OPTION_PARAMETERS = (
    CommandParameter("model-precision"), CommandParameter("text-encoder"),
    CommandParameter("text-encoder-precision"), CommandParameter("vae-decoder"),
    CommandParameter("prompt-enhancer"), CommandParameter("prompt-enhancer-precision"),
)

COMMANDS = {
    "generate": CommandSpec(
        parameters=(
            CommandParameter("provider"), CommandParameter("model"), *COMPONENT_OPTION_PARAMETERS,
            CommandParameter("device"), CommandParameter("memory-plan"),
            CommandParameter("shared-gpu-memory"), CommandParameter("lora"),
            CommandParameter("prompt", True), CommandParameter("negative-prompt"),
            CommandParameter("reference"), CommandParameter("box"),
            CommandParameter("width"), CommandParameter("height"),
            CommandParameter("aspect-ratio"), CommandParameter("resolution-tier"),
            CommandParameter("seed"), CommandParameter("num-inference-steps"),
            CommandParameter("guidance-scale"), CommandParameter("output", True),
            CommandParameter("result-json"),
        ),
        providers=_PROVIDERS,
    ),
    "server": CommandSpec(
        parameters=(
            CommandParameter("provider"), CommandParameter("model"), *COMPONENT_OPTION_PARAMETERS,
            CommandParameter("device"), CommandParameter("memory-plan"),
            CommandParameter("shared-gpu-memory"), CommandParameter("lora"),
        ),
        providers=_PROVIDERS,
    ),
    "models-pull": CommandSpec(parameters=COMPONENT_OPTION_PARAMETERS, providers=_PROVIDERS),
}


__all__ = ["COMMANDS", "MEMORY_PLANS", "PARAMS"]

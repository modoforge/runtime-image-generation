"""CLI parameter and command declarations for the MiniMax-H3-Image runtime."""

from __future__ import annotations

from modoforge_runtime_common.memory_env import SHARED_GPU_MEMORY_PARAM
from modoforge_runtime_common.memory_plan import MEMORY_PLANS
from modoforge_runtime_common.params import ParamSpec
from modoforge_runtime_common.runtime import CommandParameter, CommandSpec
from modoforge_runtime_protocol.components import option_choices

from modoforge_image_generation_minimax_h3_runtime.manifest import (
    ASPECT_RATIOS,
    DEFAULT_MODEL,
    KIND,
    PROVIDER,
    PROVIDER_NAMES,
    RESOLUTION_TIERS,
    SUPPORTED_MODEL_IDS,
    SUPPORTED_MODELS,
)

ATTENTION_BACKENDS = ("sdpa", "sage")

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
            "model identifier: the official network or Comfy-Org's pruned one; "
            "both sample their fixed 6 steps without guidance"
        ),
        example=DEFAULT_MODEL,
        default=DEFAULT_MODEL,
        choices=SUPPORTED_MODEL_IDS,
        request_sources=("top.model",),
        provider_arg="model",
    ),
    # Component options: an omitted one takes the model's first choice.
    "model-precision": ParamSpec(
        key="model-precision",
        description="weight precision of the transformer; the official network exists in bf16 only",
        example="int8",
        choices=option_choices(SUPPORTED_MODELS, "model_precision"),
        request_sources=("load_options.model_precision",),
    ),
    "text-encoder-precision": ParamSpec(
        key="text-encoder-precision",
        description="weight precision of the Qwen3-VL-32B conditioner",
        example="nvfp4",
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
            "as far as the device needs (idle components give room, then the conditioner and the transformer "
            "stream their last blocks), resident requires everything to stay loaded, staged allows components "
            "to take turns, streamed also allows block streaming; a named plan fails when the device needs a "
            "slower one"
        ),
        example="streamed",
        default="auto",
        choices=MEMORY_PLANS,
        request_sources=("load_options.memory_plan",),
        provider_arg="memory_plan",
    ),
    "shared-gpu-memory": SHARED_GPU_MEMORY_PARAM,
    "attention-backend": ParamSpec(
        key="attention-backend",
        description="attention kernel backend",
        example="sage",
        default="sdpa",
        choices=ATTENTION_BACKENDS,
        request_sources=("load_options.attention_backend",),
        provider_arg="attention_backend",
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
        description=(
            "generation prompt, or the edit instruction when references are given; "
            "it names the references in order as <Picture 1>, <Picture 2>, ..."
        ),
        example="A neon shop sign that reads \"MINIMAX\", rainy night",
        request_sources=("top.prompt",),
        provider_arg="prompt",
    ),
    "reference": ParamSpec(
        key="reference",
        description="ordered reference image path for editing or composition; repeatable, at most 16",
        example="/abs/subject.png",
        action="append",
        path_like_file=True,
        request_sources=("top.images",),
        provider_arg="references",
    ),
    "width": ParamSpec(
        key="width",
        description="image width in pixels, a multiple of 32; pass with --height",
        example=2048,
        type=int,
        request_sources=("top.width", "modoforge.width"),
        provider_arg="width",
    ),
    "height": ParamSpec(
        key="height",
        description="image height in pixels, a multiple of 32; pass with --width",
        example=2048,
        type=int,
        request_sources=("top.height", "modoforge.height"),
        provider_arg="height",
    ),
    "aspect-ratio": ParamSpec(
        key="aspect-ratio",
        description="image aspect ratio preset; combined with --resolution-tier when no explicit size is given",
        example="16:9",
        choices=ASPECT_RATIOS,
        request_sources=("top.aspect_ratio",),
        provider_arg="aspect_ratio",
    ),
    "resolution-tier": ParamSpec(
        key="resolution-tier",
        description="image scale: 2K (about 4 megapixels, the smallest the model generates) or 4K (about 16 megapixels)",
        example="4K",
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

COMPONENT_OPTION_PARAMETERS = (CommandParameter("model-precision"), CommandParameter("text-encoder-precision"))

COMMANDS = {
    "generate": CommandSpec(
        parameters=(
            CommandParameter("provider"), CommandParameter("model"), *COMPONENT_OPTION_PARAMETERS,
            CommandParameter("device"), CommandParameter("memory-plan"),
            CommandParameter("shared-gpu-memory"), CommandParameter("attention-backend"),
            CommandParameter("lora"), CommandParameter("prompt", True),
            CommandParameter("reference"),
            CommandParameter("width"), CommandParameter("height"),
            CommandParameter("aspect-ratio"), CommandParameter("resolution-tier"),
            CommandParameter("seed"), CommandParameter("output", True),
            CommandParameter("result-json"),
        ),
        providers=((KIND, PROVIDER),),
    ),
    "server": CommandSpec(
        parameters=(
            CommandParameter("provider"), CommandParameter("model"), *COMPONENT_OPTION_PARAMETERS,
            CommandParameter("device"), CommandParameter("memory-plan"),
            CommandParameter("shared-gpu-memory"), CommandParameter("attention-backend"),
            CommandParameter("lora"),
        ),
        providers=((KIND, PROVIDER),),
    ),
    "models-pull": CommandSpec(parameters=COMPONENT_OPTION_PARAMETERS, providers=((KIND, PROVIDER),)),
}


__all__ = ["ATTENTION_BACKENDS", "COMMANDS", "MEMORY_PLANS", "PARAMS"]

"""CLI parameter and command declarations for the Qwen-Image runtime."""

from __future__ import annotations

from modoforge_runtime_common.memory_env import SHARED_GPU_MEMORY_PARAM
from modoforge_runtime_common.memory_plan import MEMORY_PLANS
from modoforge_runtime_common.params import ParamSpec
from modoforge_runtime_common.runtime import CommandParameter, CommandSpec
from modoforge_runtime_protocol.components import option_choices

from modoforge_image_generation_qwen_image_runtime.manifest import (
    ASPECT_RATIOS,
    DEFAULT_MODEL,
    KIND,
    PROVIDER,
    PROVIDER_NAMES,
    RESOLUTION_TIERS,
    SUPPORTED_MODEL_IDS,
    SUPPORTED_MODELS,
)

ATTENTION_BACKENDS = ("sdpa", "flex")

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
        description="model identifier; the turbo model fixes the sampler (8 steps, no guidance)",
        example=DEFAULT_MODEL,
        default=DEFAULT_MODEL,
        choices=SUPPORTED_MODEL_IDS,
        request_sources=("top.model",),
        provider_arg="model",
    ),
    # Component options: an omitted one takes the model's first choice that fits the options given before it.
    "model-precision": ParamSpec(
        key="model-precision",
        description="weight precision of the transformer; the nvfp4 files exist for the base model only",
        example="bf16",
        choices=option_choices(SUPPORTED_MODELS, "model_precision"),
        request_sources=("load_options.model_precision",),
    ),
    "text-encoder": ParamSpec(
        key="text-encoder",
        description="text encoder: official (Qwen3-VL-8B) or heretic (its refusal-ablated derivative)",
        example="heretic",
        choices=option_choices(SUPPORTED_MODELS, "text_encoder"),
        request_sources=("load_options.text_encoder",),
    ),
    "text-encoder-precision": ParamSpec(
        key="text-encoder-precision",
        description="weight precision of the text encoder; nvfp4 exists for the heretic encoder only",
        example="w4a8",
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
    "attention-backend": ParamSpec(
        key="attention-backend",
        description="attention processor: sdpa (no compilation) or flex (compiled flex_attention)",
        example="flex",
        default="sdpa",
        choices=ATTENTION_BACKENDS,
        request_sources=("load_options.attention_backend",),
        provider_arg="attention_backend",
    ),
    "prompt-enhancer": ParamSpec(
        key="prompt-enhancer",
        description=(
            "off passes the prompt as written; official expands it with the PE-T2I/PE-I2I rewriters, "
            "which take the device before each generation and give it back after"
        ),
        example="official",
        choices=option_choices(SUPPORTED_MODELS, "prompt_enhancer"),
        request_sources=("load_options.prompt_enhancer",),
    ),
    "prompt-enhancer-precision": ParamSpec(
        key="prompt-enhancer-precision",
        description="weight precision of the prompt rewriters; needs --prompt-enhancer other than off",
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
        example="A neon shop sign that reads \"QWEN IMAGE\", rainy night",
        request_sources=("top.prompt",),
        provider_arg="prompt",
    ),
    "negative-prompt": ParamSpec(
        key="negative-prompt",
        description="negative prompt; needs --true-cfg-scale above 1 and the base (non-turbo) model",
        example="blurry, oversaturated",
        request_sources=("top.negative_prompt",),
        provider_arg="negative_prompt",
    ),
    "reference": ParamSpec(
        key="reference",
        description="ordered condition image path for editing or composition; repeatable, at most 10",
        example="/abs/subject.png",
        action="append",
        path_like_file=True,
        request_sources=("top.images",),
        provider_arg="references",
    ),
    "width": ParamSpec(
        key="width",
        description="canvas width in pixels, a multiple of 32; pass with --height",
        example=2048,
        type=int,
        request_sources=("top.width", "modoforge.width"),
        provider_arg="width",
    ),
    "height": ParamSpec(
        key="height",
        description="canvas height in pixels, a multiple of 32; pass with --width",
        example=2048,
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
        description="canvas scale: 1K (1024 side) or 2K (2048 side, the native resolution)",
        example="2K",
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
        description="denoising steps for the base model (default 40); the turbo model fixes its own",
        example=40,
        type=int,
        request_sources=("modoforge.num_inference_steps",),
        provider_arg="num_inference_steps",
    ),
    "true-cfg-scale": ParamSpec(
        key="true-cfg-scale",
        description="classifier-free guidance scale for the base model; above 1 enables the negative prompt",
        example=3.0,
        type=float,
        request_sources=("modoforge.true_cfg_scale", "modoforge.guidance_scale"),
        provider_arg="true_cfg_scale",
    ),
    "cfg-start": ParamSpec(
        key="cfg-start",
        description=(
            "fraction of the schedule run without guidance before --true-cfg-scale applies; "
            "0.5-0.7 keeps the guidance-free look while sharpening rendered text"
        ),
        example=0.6,
        type=float,
        request_sources=("modoforge.cfg_start",),
        provider_arg="cfg_start",
    ),
    "kv-cache": ParamSpec(
        key="kv-cache",
        description="reuse text and condition-image keys/values after the first step",
        example=True,
        default=True,
        action="boolean_optional",
        request_sources=("modoforge.kv_cache",),
        provider_arg="kv_cache",
    ),
    "output": ParamSpec(
        key="output",
        description="absolute output image path; PNG keeps the alpha channel of transparent generations",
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

COMPONENT_OPTION_PARAMETERS = (
    CommandParameter("model-precision"), CommandParameter("text-encoder"),
    CommandParameter("text-encoder-precision"), CommandParameter("prompt-enhancer"),
    CommandParameter("prompt-enhancer-precision"),
)

COMMANDS = {
    "generate": CommandSpec(
        parameters=(
            CommandParameter("provider"), CommandParameter("model"), *COMPONENT_OPTION_PARAMETERS,
            CommandParameter("device"), CommandParameter("memory-plan"),
            CommandParameter("shared-gpu-memory"), CommandParameter("attention-backend"),
            CommandParameter("lora"), CommandParameter("prompt", True),
            CommandParameter("negative-prompt"), CommandParameter("reference"),
            CommandParameter("width"), CommandParameter("height"),
            CommandParameter("aspect-ratio"), CommandParameter("resolution-tier"),
            CommandParameter("seed"), CommandParameter("num-inference-steps"),
            CommandParameter("true-cfg-scale"), CommandParameter("cfg-start"),
            CommandParameter("kv-cache"), CommandParameter("output", True),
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

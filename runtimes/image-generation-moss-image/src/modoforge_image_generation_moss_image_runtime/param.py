"""CLI parameter and command declarations for the MOSS-Image runtime."""

from __future__ import annotations

from modoforge_runtime_common.memory_env import SHARED_GPU_MEMORY_PARAM
from modoforge_runtime_common.memory_plan import MEMORY_PLANS
from modoforge_runtime_common.params import ParamSpec
from modoforge_runtime_common.runtime import CommandParameter, CommandSpec
from modoforge_runtime_protocol.components import option_choices

from modoforge_image_generation_moss_image_runtime.manifest import (
    ASPECT_RATIOS,
    DEFAULT_MODEL,
    KIND,
    PROVIDER,
    PROVIDER_NAMES,
    RESOLUTION_TIERS,
    SUPPORTED_MODEL_IDS,
    SUPPORTED_MODELS,
)

PROMPT_ENHANCER_MODES = ("off", "on")
SKIP_LAYERS_NONE = "none"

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
        description="model identifier: the Base or the SFT checkpoint",
        example=DEFAULT_MODEL,
        default=DEFAULT_MODEL,
        choices=SUPPORTED_MODEL_IDS,
        request_sources=("top.model",),
        provider_arg="model",
    ),
    # Component options: an omitted one takes the model's first choice that fits the options given before it.
    "model-precision": ParamSpec(
        key="model-precision",
        description="weight precision of the transformer",
        example="bf16",
        choices=option_choices(SUPPORTED_MODELS, "model_precision"),
        request_sources=("load_options.model_precision",),
    ),
    "text-encoder": ParamSpec(
        key="text-encoder",
        description="text encoder: official (Qwen3.5-9B) or heretic (its refusal-ablated derivative)",
        example="heretic",
        choices=option_choices(SUPPORTED_MODELS, "text_encoder"),
        request_sources=("load_options.text_encoder",),
    ),
    "text-encoder-precision": ParamSpec(
        key="text-encoder-precision",
        description="weight precision of the text encoder; w4a8 exists for the official encoder only",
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
    "prompt-enhancer": ParamSpec(
        key="prompt-enhancer",
        description=(
            "off passes the prompt as written; on expands a short idea into the detailed caption "
            "MOSS-Image was trained on, using the selected text encoder's own Qwen3.5-9B weights as "
            "an instruct model (layout JSON prompts are never rewritten)"
        ),
        example="on",
        default="off",
        choices=PROMPT_ENHANCER_MODES,
        request_sources=("load_options.prompt_enhancer",),
        provider_arg="prompt_enhancer",
    ),
    "lora": ParamSpec(
        key="lora",
        description="composable LoRA as id or id:scale; repeatable, applied in order",
        example="nsfw-uncensored:0.8",
        action="append",
        request_sources=("modoforge.loras", "top.loras"),
        provider_arg="loras",
    ),
    "prompt": ParamSpec(
        key="prompt",
        description=(
            "natural-language caption, tag sequence, or a compiled layout JSON object "
            "(bbox_format yxyx, bbox_coord_space abs_centralized); omit when --layout is given"
        ),
        example="A sticky note on a fridge door, handwritten in Chinese: \"记得买牛奶\"",
        request_sources=("top.prompt",),
        provider_arg="prompt",
    ),
    "layout": ParamSpec(
        key="layout",
        description=(
            "layout draft or compiled layout JSON file; a draft (width/height, abs xyxy pixel boxes) "
            "is compiled into the model prompt and fixes the canvas to its dimensions"
        ),
        example="/abs/layout.json",
        path_like_file=True,
        provider_arg="layout",
    ),
    "negative-prompt": ParamSpec(
        key="negative-prompt",
        description="negative prompt; needs --guidance-scale other than 1",
        example="nsfw, worst quality, bad anatomy, watermark, jpeg artifact",
        request_sources=("top.negative_prompt",),
        provider_arg="negative_prompt",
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
        description="total pixel budget of the preset canvas: 1M (1024x1024 class), 1.5M or 2M",
        example="2M",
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
        description="Euler denoising steps (default 50; the model is tuned for 50 or more)",
        example=50,
        type=int,
        request_sources=("modoforge.num_inference_steps",),
        provider_arg="num_inference_steps",
    ),
    "guidance-scale": ParamSpec(
        key="guidance-scale",
        description="classifier-free guidance scale (default 3.0, recommended 3-6); 1 disables guidance",
        example=3.0,
        type=float,
        request_sources=("modoforge.guidance_scale",),
        provider_arg="guidance_scale",
    ),
    "uncond-skip-layers": ParamSpec(
        key="uncond-skip-layers",
        description=(
            "comma-separated zero-based DiT block indices skipped in the negative-branch forward "
            "(default 22; 22, 24 and 26 all help); none disables skipping"
        ),
        example="22",
        type=str,
        request_sources=("modoforge.uncond_skip_layers",),
        provider_arg="uncond_skip_layers",
    ),
    "slg-layers": ParamSpec(
        key="slg-layers",
        description="comma-separated block indices for an additional positive-branch skip-layer guidance forward",
        example="24",
        type=str,
        request_sources=("modoforge.slg_layers",),
        provider_arg="slg_layers",
    ),
    "slg-scale": ParamSpec(
        key="slg-scale",
        description="skip-layer guidance strength applied with --slg-layers (default 0 = off)",
        example=3.0,
        type=float,
        request_sources=("modoforge.slg_scale",),
        provider_arg="slg_scale",
    ),
    "output": ParamSpec(
        key="output",
        description="absolute output image path (PNG recommended)",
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
    CommandParameter("text-encoder-precision"),
)

COMMANDS = {
    "generate": CommandSpec(
        parameters=(
            CommandParameter("provider"), CommandParameter("model"), *COMPONENT_OPTION_PARAMETERS,
            CommandParameter("device"), CommandParameter("memory-plan"),
            CommandParameter("shared-gpu-memory"),
            CommandParameter("prompt-enhancer"), CommandParameter("lora"),
            CommandParameter("prompt"), CommandParameter("layout"),
            CommandParameter("negative-prompt"),
            CommandParameter("width"), CommandParameter("height"),
            CommandParameter("aspect-ratio"), CommandParameter("resolution-tier"),
            CommandParameter("seed"), CommandParameter("num-inference-steps"),
            CommandParameter("guidance-scale"), CommandParameter("uncond-skip-layers"),
            CommandParameter("slg-layers"), CommandParameter("slg-scale"),
            CommandParameter("output", True), CommandParameter("result-json"),
        ),
        providers=((KIND, PROVIDER),),
    ),
    "server": CommandSpec(
        parameters=(
            CommandParameter("provider"), CommandParameter("model"), *COMPONENT_OPTION_PARAMETERS,
            CommandParameter("device"), CommandParameter("memory-plan"),
            CommandParameter("shared-gpu-memory"),
            CommandParameter("prompt-enhancer"), CommandParameter("lora"),
        ),
        providers=((KIND, PROVIDER),),
    ),
    "models-pull": CommandSpec(parameters=COMPONENT_OPTION_PARAMETERS, providers=((KIND, PROVIDER),)),
}


__all__ = ["COMMANDS", "MEMORY_PLANS", "PARAMS", "PROMPT_ENHANCER_MODES", "SKIP_LAYERS_NONE"]

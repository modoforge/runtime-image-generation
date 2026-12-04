"""The single owner of Qwen-Image 2.1 weights: component loading, LoRAs, prompt rewriting, sampling.

Everything heavy (torch, diffusers, transformers, Pillow) is imported inside methods so
the runtime CLI and tests import this module without the inference stack. The engine
never touches pipelines directly; it calls this store.
"""

from __future__ import annotations

import importlib
import json
import math
import os
import tempfile
from collections.abc import Mapping, Sequence
from functools import partial
from pathlib import Path
from typing import Any

from modoforge_runtime_common.block_stream import stream_diffusers_model
from modoforge_runtime_common.lora import LoraCatalog
from modoforge_runtime_common.memory_env import MemoryEnvironment
from modoforge_runtime_common.memory_plan import fitting_tile
from modoforge_runtime_common.phase_residency import PhaseResidency

from modoforge_image_generation_qwen_image_runtime.errors import (
    InvalidArgumentError,
    MissingDependencyError,
    ProviderExecutionError,
)
from modoforge_image_generation_qwen_image_runtime.manifest import (
    COMPONENTS,
    DEFAULT_CANVAS_PIXELS,
    MODELS_BY_ID,
    REWRITER_VISION_PIXELS,
    UNIT_DEMANDS,
    component_catalog,
    request_activations,
    rewriter_activation,
)
from modoforge_image_generation_qwen_image_runtime.providers.lora import LoraSelection
from modoforge_image_generation_qwen_image_runtime.providers.request import (
    QwenImageGenerationRequest,
)
from modoforge_image_generation_qwen_image_runtime.providers.weights import (
    load_rewriter,
    load_text_encoder,
    load_transformer,
)

STYLE_ADAPTER_PREFIX = "style:"
PIPELINE_COLLECTION = "qwen-image-2.1"
# The rewriters reason at length before the JSON answer; a reply that fills the window never reached it.
REWRITER_MAX_NEW_TOKENS = 4096
REWRITER_TASKS = ("t2i", "i2i")
# The chat template opens the reasoning block itself, so a reply carries only its closing tag.
_THINK_END = "</think>"


class QwenImageComponentStore:
    """Loads a model's selected components into shared diffusers components and runs requests against them.

    Loading only builds module shells bound to their weight files, official bf16 shards and
    ComfyUI-layout quantized files alike. The prompt rewriters, the text encoder, the
    transformer and the VAE are units of one ``PhaseResidency``: each reaches the device when
    the pipeline first runs it and gives room back when a later phase needs it.
    """

    def __init__(self, *, models_root: Path, catalog: LoraCatalog) -> None:
        self.models_root = Path(models_root)
        self.catalog = catalog
        self.model: str | None = None
        self.workflow: str | None = None
        self.distilled = False
        self.device: str | None = None
        self.residency: PhaseResidency | None = None
        # role -> component id, as the component catalogue's ``select`` returns them.
        self.components: dict[str, str] = {}
        # task -> (rewriter, processor, system prompt) for the selected PE rewriters.
        self.rewriters: dict[str, tuple[Any, Any, str]] = {}
        self.pipeline: Any = None
        self.manager: Any = None
        self.transformer: Any = None
        self.text_encoder: Any = None
        self.vae: Any = None
        self.adapters: dict[str, float] = {}

    def load_components(
        self,
        *,
        model: str,
        components: Mapping[str, str],
        device: str,
        memory_plan: str,
        attention_backend: str,
        shared_gpu_memory: int = 0,
    ) -> None:
        torch = self._import("torch")
        diffusers = self._import("diffusers")
        transformers = self._import("transformers")
        spec = MODELS_BY_ID[model]
        catalog = component_catalog(self.models_root)
        directories = {role: catalog.directory(name) for role, name in components.items()}
        transformer_id, text_encoder_id, vae_id = (components[role] for role in ("transformer", "text_encoder", "vae"))
        dtype = torch.bfloat16
        self.model, self.workflow, self.device = model, str(spec["workflow"]), device
        self.distilled = bool(spec["distilled"])
        self.components = dict(components)
        self.residency = PhaseResidency(device=device, plan=memory_plan, shared_gpu_memory=shared_gpu_memory)

        # Units register in pipeline order: prompt rewriting, encoding, denoising, decoding.
        self.rewriters = {}
        for task in REWRITER_TASKS:
            if f"prompt_rewriter_{task}" in components:
                self._add_rewriter(task, dtype=dtype)
        self.text_encoder = load_text_encoder(
            catalog.weight_files(text_encoder_id), directories["text_encoder"], device=device, dtype=dtype,
        )
        self.transformer = load_transformer(
            catalog.weight_files(transformer_id), directories["transformer"], device=device, dtype=dtype,
        )
        self.vae = stream_diffusers_model(
            diffusers.AutoencoderKLQwenImage21, directories["vae"], catalog.weight_files(vae_id),
            compute_dtype=dtype, device=device,
        )
        estimates = self.size_request(DEFAULT_CANVAS_PIXELS, (), self.residency.environment)
        for name, module, component_id in (
            ("text_encoder", self.text_encoder, text_encoder_id), ("transformer", self.transformer, transformer_id),
            ("vae", self.vae, vae_id),
        ):
            self.residency.add(
                name, module, demand=UNIT_DEMANDS[name], activation_bytes=estimates[name],
                declaration=COMPONENTS[component_id],
            )
        processor = transformers.Qwen3VLProcessor.from_pretrained(directories["processor"])
        scheduler = diffusers.FlowMatchEulerDiscreteScheduler.from_pretrained(directories["scheduler"])

        self.manager = diffusers.ComponentsManager()
        self.pipeline = diffusers.ModularPipeline.from_pretrained(
            directories["pipeline_index"], components_manager=self.manager, collection=PIPELINE_COLLECTION,
        )
        self.pipeline.update_components(
            transformer=self.transformer, text_encoder=self.text_encoder, vae=self.vae,
            processor=processor, scheduler=scheduler,
        )
        if attention_backend == "flex":
            from diffusers.models.transformers.transformer_qwenimage21 import (
                QwenImage21FlexAttnProcessor,
            )

            self.transformer.set_attn_processor(QwenImage21FlexAttnProcessor())
            self.transformer.compile()

    def _add_rewriter(self, task: str, *, dtype: Any) -> None:
        """Bind the selected PE rewriter for ``task`` as a unit of its own."""
        transformers = self._import("transformers")
        component_id = self.components[f"prompt_rewriter_{task}"]
        catalog = component_catalog(self.models_root)
        directory = catalog.directory(component_id)
        rewriter = load_rewriter(
            catalog.weight_files(component_id), directory, device=self.device, dtype=dtype,
        )
        self.rewriters[task] = (
            rewriter, transformers.AutoProcessor.from_pretrained(directory),
            (directory / "system_prompt.txt").read_text(encoding="utf-8").strip(),
        )
        self.residency.add(
            f"prompt_rewriter_{task}", rewriter, demand=UNIT_DEMANDS["prompt_rewriter"],
            activation_bytes=rewriter_activation(component_id), declaration=COMPONENTS[component_id],
        )

    def size_request(self, pixels: int, condition_pixels: Sequence[int], environment: MemoryEnvironment) -> dict[str, int]:
        """Activation estimates for a ``pixels`` canvas conditioned on images of ``condition_pixels``.

        The VAE works in the largest tiles that fit when a frame does not.
        """
        decode = COMPONENTS[self.components["vae"]]["memory"]
        # A VAE that ran out of device memory before has that much less room for a frame.
        room = environment.device_bytes - self.vae.block_streamer.fixed_bytes - self.residency.shortfall("vae")
        frame = max([pixels, *condition_pixels])
        self.vae.use_tiling = decode["activation_per_pixel"] * frame > room
        if self.vae.use_tiling:
            side = fitting_tile(decode["tile_sides"], decode["activation_per_pixel"], room)
            self.vae.tile_sample_min_height = self.vae.tile_sample_min_width = side
            self.vae.tile_sample_stride_height = self.vae.tile_sample_stride_width = side * 3 // 4
            frame = side * side
        return request_activations(self.components, pixels=pixels, condition_pixels=condition_pixels, frame_pixels=frame)

    def plan_placement(self) -> dict[str, Any]:
        """Residency one request gets on this device; fails when the requested memory plan cannot hold it."""
        return self.residency.preview()

    def warm(self) -> None:
        """Load the transformer now, so a server is ready (and has failed, if it must) before its first request."""
        self.residency.activate("transformer")

    def attach_loras(self, selections: Sequence[LoraSelection]) -> None:
        self.adapters = {}
        for selection in selections:
            record, _status = self.catalog.record(selection.id)
            name = f"{STYLE_ADAPTER_PREFIX}{record.id}"
            try:
                self.pipeline.load_lora_weights(str(self.catalog.file_path(record)), adapter_name=name)
            except Exception as exc:
                raise ProviderExecutionError(
                    f"failed to load LoRA {selection.id!r}: {exc}", reason="lora_load_failed",
                ) from exc
            self.adapters[name] = selection.scale
        # PEFT creates adapters beside the transformer's device stubs; they belong wherever the unit is.
        self.residency.settle()
        self._apply_adapter_weights()

    def _apply_adapter_weights(self) -> None:
        if self.adapters:
            self.pipeline.set_adapters(list(self.adapters), list(self.adapters.values()))

    def run(self, request: QwenImageGenerationRequest) -> dict[str, Any]:
        torch = self._import("torch")
        images = [self._load_image(path) for path in request.references]
        kwargs: dict[str, Any] = {
            "output_resolution": request.output_resolution,
            "use_kv_cache": request.kv_cache,
            "output": "images",
        }
        if request.canvas is not None:
            kwargs["height"], kwargs["width"] = request.canvas
        if images:
            kwargs["image"] = images
        if not self.distilled:
            if request.num_inference_steps is not None:
                kwargs["num_inference_steps"] = request.num_inference_steps
            self._configure_guidance(request)
            if request.negative_prompt is not None and request.true_cfg_scale > 1:
                kwargs["negative_prompt"] = request.negative_prompt
        generator = torch.Generator(device="cpu")
        seed = request.seed if request.seed is not None else int.from_bytes(os.urandom(4), "little")
        kwargs["generator"] = generator
        if request.loras:
            scales = {f"{STYLE_ADAPTER_PREFIX}{selection.id}": selection.scale for selection in request.loras}
            self.adapters = {name: scales.get(name, scale) for name, scale in self.adapters.items()}
            self._apply_adapter_weights()
        # An edit without an explicit canvas is derived by the pipeline at the output resolution, the area it
        # also resizes every condition image to.
        height, width = request.canvas or (request.output_resolution, request.output_resolution)
        condition_pixels = [request.output_resolution**2] * len(images)

        def attempt() -> tuple[str | None, Any]:
            # A request run again after it ran out of device memory starts from the same noise.
            generator.manual_seed(seed)
            caption = None
            if self.rewriters:
                caption = self.rewrite_prompt(request.prompt, images)
            try:
                result = self.pipeline(prompt=request.prompt if caption is None else caption, **kwargs)
            except Exception as exc:
                raise ProviderExecutionError(f"Qwen-Image generation failed: {exc}", reason="generation_failed") from exc
            return caption, result

        caption, result = self.residency.run(partial(self.size_request, height * width, condition_pixels), attempt)
        image = result[0]
        self._save_image(image, request.output)
        return {
            "seed": seed, "width": image.width, "height": image.height, "caption": caption,
            "warnings": list(self.residency.warnings),
        }

    def _configure_guidance(self, request: QwenImageGenerationRequest) -> None:
        diffusers = self._import("diffusers")
        enabled = request.negative_prompt is not None and request.true_cfg_scale > 1
        guider = diffusers.ClassifierFreeGuidance(
            guidance_scale=request.true_cfg_scale if enabled else 1.0,
            start=request.cfg_start if enabled else 0.0,
        )
        self.pipeline.update_components(guider=guider)

    def rewrite_prompt(self, prompt: str, images: list[Any]) -> str:
        """Expand a short request with the selected PE rewriter of its task."""
        torch = self._import("torch")
        task = "i2i" if images else "t2i"
        rewriter, processor, system_prompt = self.rewriters[task]
        content: list[dict[str, Any]] = []
        side = math.isqrt(REWRITER_VISION_PIXELS // max(len(images), 1))
        for image in images:
            view = image.copy()
            view.thumbnail((side, side))
            content.append({"type": "image", "image": view})
        content.append({"type": "text", "text": prompt})
        messages = [
            {"role": "system", "content": [{"type": "text", "text": system_prompt}]},
            {"role": "user", "content": content},
        ]
        # ``generate`` encodes the condition images before the model's first forward, so no hook has run yet.
        self.residency.activate(f"prompt_rewriter_{task}")
        try:
            inputs = processor.apply_chat_template(
                messages, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt",
            ).to(self.device)
            with torch.no_grad():
                generated = rewriter.generate(**inputs, max_new_tokens=REWRITER_MAX_NEW_TOKENS, do_sample=False)
            new_tokens = generated[:, inputs["input_ids"].shape[1]:]
            text = processor.batch_decode(new_tokens, skip_special_tokens=True)[0]
        except Exception as exc:
            raise ProviderExecutionError(f"prompt rewriting failed: {exc}", reason="prompt_rewrite_failed") from exc
        if new_tokens.shape[1] >= REWRITER_MAX_NEW_TOKENS:
            raise ProviderExecutionError(
                f"prompt rewriter did not finish its reply within {REWRITER_MAX_NEW_TOKENS} tokens",
                reason="prompt_rewrite_failed",
            )
        return parse_rewriter_output(text)

    def _save_image(self, image: Any, output: Path) -> None:
        output = Path(output)
        output.parent.mkdir(parents=True, exist_ok=True)
        if output.suffix.lower() in {".jpg", ".jpeg"} and image.mode == "RGBA":
            image = image.convert("RGB")
        fd, raw_temp = tempfile.mkstemp(prefix=f".{output.stem}.", suffix=output.suffix or ".png", dir=output.parent)
        os.close(fd)
        temp = Path(raw_temp)
        try:
            image.save(temp)
            os.replace(temp, output)
        finally:
            temp.unlink(missing_ok=True)

    @staticmethod
    def _load_image(path: Path) -> Any:
        from PIL import Image

        path = Path(path)
        if not path.is_file():
            raise InvalidArgumentError(f"condition image does not exist: {path}", reason="reference_missing")
        return Image.open(path).convert("RGBA")

    def close(self) -> None:
        self.pipeline = None
        self.manager = None
        self.transformer = None
        self.text_encoder = None
        self.vae = None
        self.rewriters = {}
        self.residency = None
        self.adapters = {}
        try:
            torch = self._import("torch")
        except MissingDependencyError:
            return
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    @staticmethod
    def _import(name: str) -> Any:
        try:
            return importlib.import_module(name)
        except ImportError as exc:
            raise MissingDependencyError(
                f"{name} is required for Qwen-Image inference", reason=f"{name}_missing",
            ) from exc


def parse_rewriter_output(text: str) -> str:
    """Extract the rewritten prompt from a PE rewriter reply (reasoning, then a JSON line or plain text)."""
    cleaned = text.rpartition(_THINK_END)[2].strip()
    start, end = cleaned.find("{"), cleaned.rfind("}")
    if start != -1 and end > start:
        try:
            payload = json.loads(cleaned[start:end + 1])
        except ValueError:
            payload = None
        if isinstance(payload, dict):
            for key in ("rewritten_prompt", "prompt", "edit_prompt"):
                value = payload.get(key)
                if isinstance(value, str) and value.strip():
                    return value.strip()
    if not cleaned:
        raise ProviderExecutionError("prompt rewriter returned an empty reply", reason="prompt_rewrite_failed")
    return cleaned


__all__ = ["PIPELINE_COLLECTION", "QwenImageComponentStore", "parse_rewriter_output"]

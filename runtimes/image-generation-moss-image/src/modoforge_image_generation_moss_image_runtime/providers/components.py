"""The single owner of MOSS-Image weights: component loading, LoRAs, prompt enhancement, sampling.

Everything heavy (torch, diffusers, transformers, comfy-kitchen, Pillow) is imported inside
methods so the runtime CLI and tests import this module without the inference stack. The
engine never touches the pipeline directly; it calls this store.

Loading only builds module shells bound to their weight files. The text model, the
transformer and the VAE are units of one ``PhaseResidency``: each reaches the device when
the pipeline first runs it and gives room back when a later phase needs it. The text model
streams its decoder layers through whatever room is left, unless it doubles as the prompt
enhancer: autoregressive generation runs only on a whole model. comfy-kitchen
``QuantizedTensor`` parameters never pass through accelerate hooks.
"""

from __future__ import annotations

import importlib
import os
import tempfile
from collections.abc import Iterable, Mapping, Sequence
from functools import partial
from pathlib import Path
from typing import Any

from modoforge_runtime_common.block_stream import stream_diffusers_model
from modoforge_runtime_common.comfy_quant import FORMAT_INT8, FORMAT_W4A8, kernel_report
from modoforge_runtime_common.lora import LoraCatalog
from modoforge_runtime_common.memory_env import MemoryEnvironment
from modoforge_runtime_common.memory_plan import fitting_tile
from modoforge_runtime_common.phase_residency import PhaseResidency

from modoforge_image_generation_moss_image_runtime.errors import (
    MissingDependencyError,
    ProviderExecutionError,
)
from modoforge_image_generation_moss_image_runtime.manifest import (
    COMPONENTS,
    DEFAULT_CANVAS_PIXELS,
    FORMAT_COMFY,
    MAX_SEQUENCE_LENGTH,
    MODELS_BY_ID,
    QUANT_INT8,
    QUANT_W4A8,
    UNIT_DEMANDS,
    component_catalog,
    request_activations,
    text_encoder_declaration,
)
from modoforge_image_generation_moss_image_runtime.providers.lora import (
    LoraSelection,
    to_diffusers_state_dict,
)
from modoforge_image_generation_moss_image_runtime.providers.prompt_enhancer import (
    MAX_NEW_TOKENS,
    build_messages,
    parse_enhancer_output,
)
from modoforge_image_generation_moss_image_runtime.providers.request import (
    MossImageGenerationRequest,
)
from modoforge_image_generation_moss_image_runtime.providers.weights import (
    load_text_model,
    load_transformer,
)

ADAPTER_PREFIX = "lora:"
VAE_DOWNSCALE = 8
# Manifest quantization label -> comfy_quant descriptor format it is made of.
KERNEL_FORMAT = {QUANT_INT8: FORMAT_INT8, QUANT_W4A8: FORMAT_W4A8}


class MossImageComponentStore:
    """Loads a model's selected components into the vendored MOSS pipeline and runs requests against them."""

    def __init__(self, *, models_root: Path, catalog: LoraCatalog) -> None:
        self.models_root = Path(models_root)
        self.catalog = catalog
        self.model: str | None = None
        self.workflow: str | None = None
        self.device: str | None = None
        self.residency: PhaseResidency | None = None
        # role -> component id, as the component catalogue's ``select`` returns them.
        self.components: dict[str, str] = {}
        self.prompt_enhancer: str = "off"
        self.pipeline: Any = None
        self.transformer: Any = None
        # Root text model: Qwen3_5ForConditionalGeneration (enhancer on) or Qwen3_5Model.
        self.text_model: Any = None
        self.language_model: Any = None
        self.vae: Any = None
        self.tokenizer: Any = None
        self.adapters: dict[str, float] = {}
        self.kernel_info: dict[str, Any] | None = None
        self.warnings: list[str] = []

    # ------------------------------------------------------------------ loading

    def load_components(
        self,
        *,
        model: str,
        components: Mapping[str, str],
        device: str,
        memory_plan: str,
        prompt_enhancer: str,
        shared_gpu_memory: int = 0,
    ) -> None:
        torch = self._import("torch")
        diffusers = self._import("diffusers")
        transformers = self._import("transformers")
        pipeline_module = self._import("modoforge_image_generation_moss_image_runtime.providers.moss_pipeline")
        catalog = component_catalog(self.models_root)
        directories = {role: catalog.directory(name) for role, name in components.items()}
        transformer_id, text_encoder_id, vae_id = (components[role] for role in ("transformer", "text_encoder", "vae"))
        self.model, self.workflow, self.device = model, str(MODELS_BY_ID[model]["workflow"]), device
        self.components = dict(components)
        self.prompt_enhancer = prompt_enhancer
        self.warnings = []
        if any(COMPONENTS[name]["format"] == FORMAT_COMFY for name in components.values()):
            self._check_kernels(components.values())

        # The enhancer generates token by token with the text encoder's own model, head included.
        with_head = prompt_enhancer == "on"
        try:
            self.text_model = load_text_model(
                catalog.weight_files(text_encoder_id), directories["text_encoder"],
                with_head=with_head, dtype=torch.bfloat16, device=device,
            )
            self.transformer = load_transformer(
                catalog.weight_files(transformer_id), directories["transformer"],
                transformer_class=pipeline_module.MOSSImageTransformer, device=device, dtype=torch.bfloat16,
            )
        except (KeyError, ValueError, TypeError) as exc:
            raise ProviderExecutionError(
                f"model {model!r} weights do not match the model layout: {exc}", reason="weights_invalid",
            ) from exc
        self.language_model = self.text_model if with_head else None
        text_encoder = self.text_model.model if with_head else self.text_model
        self.tokenizer = transformers.AutoTokenizer.from_pretrained(directories["tokenizer"])
        self.vae = stream_diffusers_model(
            diffusers.AutoencoderKLFlux2, directories["vae"], catalog.weight_files(vae_id),
            compute_dtype=torch.float32, device=device,
        )
        self.residency = PhaseResidency(device=device, plan=memory_plan, shared_gpu_memory=shared_gpu_memory)
        estimates = self.size_request(DEFAULT_CANVAS_PIXELS, self.residency.environment)
        self.residency.add(
            "text_encoder", self.text_model, demand=UNIT_DEMANDS["generator" if with_head else "text_encoder"],
            activation_bytes=estimates["text_encoder"],
            declaration=text_encoder_declaration(text_encoder_id, prompt_enhancer),
        )
        for name, module, component_id in (("transformer", self.transformer, transformer_id), ("vae", self.vae, vae_id)):
            self.residency.add(
                name, module, demand=UNIT_DEMANDS[name], activation_bytes=estimates[name],
                declaration=COMPONENTS[component_id],
            )
        scheduler = pipeline_module.MOSSImageScheduler.from_pretrained(directories["scheduler"])
        self.pipeline = pipeline_module.MOSSImagePipeline(
            self.transformer, scheduler, text_encoder=text_encoder, tokenizer=self.tokenizer, vae=self.vae,
        )
        self.pipeline.execution_device = device
        self.pipeline.set_progress_bar_config(disable=True)

    def size_request(self, pixels: int, environment: MemoryEnvironment) -> dict[str, int]:
        """Activation estimates for a ``pixels`` canvas; the VAE works in the largest tiles that fit when the canvas does not."""
        decode = COMPONENTS[self.components["vae"]]["memory"]
        # A VAE that ran out of device memory before has that much less room for a canvas.
        room = environment.device_bytes - self.vae.block_streamer.fixed_bytes - self.residency.shortfall("vae")
        decoded = pixels
        self.vae.use_tiling = decode["activation_per_pixel"] * pixels > room
        if self.vae.use_tiling:
            side = fitting_tile(decode["tile_sides"], decode["activation_per_pixel"], room)
            self.vae.tile_sample_min_size, self.vae.tile_latent_min_size = side, side // VAE_DOWNSCALE
            decoded = side * side
        return request_activations(
            self.components, pixels=pixels, frame_pixels=decoded, prompt_enhancer=self.prompt_enhancer,
        )

    def plan_placement(self) -> dict[str, Any]:
        """Residency one request gets on this device; fails when the requested memory plan cannot hold it."""
        return self.residency.preview()

    def warm(self) -> None:
        """Load the transformer now, so a server is ready (and has failed, if it must) before its first request."""
        self.residency.activate("transformer")

    def _check_kernels(self, component_ids: Iterable[str]) -> None:
        try:
            self.kernel_info = kernel_report()
        except ImportError as exc:
            raise MissingDependencyError(
                "comfy-kitchen is required for the quantized MOSS-Image components", reason="comfy_kitchen_missing",
            ) from exc
        if not self.kernel_info["backends"].get("cuda"):
            self.warnings.append(
                "comfy-kitchen CUDA backend is unavailable (needs a cu130 torch build); "
                "quantized linears fall back to slower backends"
            )
        used = {
            KERNEL_FORMAT[str(COMPONENTS[name]["quantization"])]
            for name in component_ids if COMPONENTS[name]["format"] == FORMAT_COMFY
        }
        fallback = sorted(used & set(self.kernel_info["fallback"]))
        if fallback:
            self.warnings.append(f"this GPU lacks native kernels for {', '.join(fallback)}; those linears dequantize per matmul")

    # -------------------------------------------------------------------- LoRAs

    def attach_loras(self, selections: Sequence[LoraSelection]) -> None:
        self.adapters = {}
        if not selections:
            return
        from safetensors.torch import load_file

        for selection in selections:
            record, _status = self.catalog.record(selection.id)
            name = f"{ADAPTER_PREFIX}{record.id}"
            try:
                weights, alpha_tensors = to_diffusers_state_dict(load_file(str(self.catalog.file_path(record))))
                network_alphas = {key: float(value) for key, value in alpha_tensors.items()} or None
                self.transformer.load_lora_adapter(
                    weights, prefix="transformer", adapter_name=name, network_alphas=network_alphas,
                )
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
            self.transformer.set_adapters(list(self.adapters), list(self.adapters.values()))

    # ---------------------------------------------------------------- generation

    def run(self, request: MossImageGenerationRequest) -> dict[str, Any]:
        torch = self._import("torch")
        if request.loras:
            scales = {f"{ADAPTER_PREFIX}{selection.id}": selection.scale for selection in request.loras}
            self.adapters = {name: scales.get(name, scale) for name, scale in self.adapters.items()}
            self._apply_adapter_weights()
        seed = request.seed if request.seed is not None else int.from_bytes(os.urandom(4), "little")
        height, width = request.canvas
        kwargs: dict[str, Any] = {
            "height": height, "width": width,
            "num_inference_steps": request.num_inference_steps,
            "guidance_scale": request.guidance_scale,
            "uncond_skip_layers": request.uncond_skip_layers,
            "slg_layers": request.slg_layers or None,
            "slg_scale": request.slg_scale,
            "generator": torch.Generator(device="cpu"), "output_type": "latent",
            "max_sequence_length": MAX_SEQUENCE_LENGTH,
        }

        def attempt() -> tuple[str | None, Any]:
            # A request run again after it ran out of device memory starts from the same noise.
            kwargs["generator"].manual_seed(seed)
            caption = None
            try:
                if self.prompt_enhancer == "on" and not request.layout:
                    caption = self.enhance_prompt(request.prompt)
                kwargs["prompt_embeds"], kwargs["prompt_attention_mask"] = self.pipeline.encode_prompt(
                    request.prompt if caption is None else caption, MAX_SEQUENCE_LENGTH,
                )
                if request.guidance_scale != 1.0:
                    kwargs["negative_prompt_embeds"], kwargs["negative_prompt_attention_mask"] = (
                        self.pipeline.encode_prompt(request.negative_prompt, MAX_SEQUENCE_LENGTH)
                    )
                latents = self.pipeline(**kwargs).images
                return caption, self.pipeline.decode_latents(latents, "pil")[0]
            except ProviderExecutionError:
                raise
            except Exception as exc:
                raise ProviderExecutionError(f"MOSS-Image generation failed: {exc}", reason="generation_failed") from exc

        caption, image = self.residency.run(partial(self.size_request, height * width), attempt)
        self._save_image(image, request.output)
        return {
            "seed": seed, "width": image.width, "height": image.height, "caption": caption,
            "warnings": [*self.warnings, *self.residency.warnings],
        }

    def enhance_prompt(self, prompt: str) -> str:
        """Expand a short request into a dense caption with the text encoder's model (lm_head loaded)."""
        torch = self._import("torch")
        if self.language_model is None:
            raise ProviderExecutionError("prompt enhancer weights are not loaded", reason="prompt_enhance_failed")
        self.residency.activate("text_encoder")
        try:
            text = self.tokenizer.apply_chat_template(
                build_messages(prompt), tokenize=False, add_generation_prompt=True, enable_thinking=False,
            )
            inputs = self.tokenizer(text, return_tensors="pt").to(self.device)
            generate_kwargs: dict[str, Any] = {"max_new_tokens": MAX_NEW_TOKENS, "do_sample": False}
            if self.tokenizer.eos_token_id is not None:
                generate_kwargs["eos_token_id"] = self.tokenizer.eos_token_id
                generate_kwargs["pad_token_id"] = self.tokenizer.pad_token_id or self.tokenizer.eos_token_id
            with torch.no_grad():
                generated = self.language_model.generate(**inputs, **generate_kwargs)
            reply = self.tokenizer.decode(generated[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        except Exception as exc:
            raise ProviderExecutionError(f"prompt enhancement failed: {exc}", reason="prompt_enhance_failed") from exc
        return parse_enhancer_output(reply)

    def _save_image(self, image: Any, output: Path) -> None:
        output = Path(output)
        output.parent.mkdir(parents=True, exist_ok=True)
        fd, raw_temp = tempfile.mkstemp(prefix=f".{output.stem}.", suffix=output.suffix or ".png", dir=output.parent)
        os.close(fd)
        temp = Path(raw_temp)
        try:
            image.save(temp)
            os.replace(temp, output)
        finally:
            temp.unlink(missing_ok=True)

    def close(self) -> None:
        self.pipeline = None
        self.transformer = None
        self.text_model = None
        self.language_model = None
        self.vae = None
        self.tokenizer = None
        self.residency = None
        self.adapters = {}
        try:
            torch = self._import("torch")
        except MissingDependencyError:
            return
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # ----------------------------------------------------------------- helpers

    @staticmethod
    def _import(name: str) -> Any:
        try:
            return importlib.import_module(name)
        except ImportError as exc:
            raise MissingDependencyError(
                f"{name} is required for MOSS-Image inference", reason=f"{name.rsplit('.', 1)[-1]}_missing",
            ) from exc


__all__ = ["ADAPTER_PREFIX", "MossImageComponentStore"]

"""The single owner of MiniMax-H3-Image weights: component loading, LoRAs, sampling.

Everything heavy (torch, diffusers, transformers, Pillow) is imported inside methods so
the runtime CLI and tests import this module without the inference stack. The engine
never touches the pipeline directly; it calls this store.
"""

from __future__ import annotations

import importlib
import os
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from modoforge_runtime_common.block_stream import stream_diffusers_model
from modoforge_runtime_common.lora import LoraCatalog, read_safetensors_header
from modoforge_runtime_common.phase_residency import PhaseResidency

from modoforge_image_generation_minimax_h3_runtime.errors import (
    InvalidArgumentError,
    MissingDependencyError,
    ProviderExecutionError,
)
from modoforge_image_generation_minimax_h3_runtime.manifest import (
    COMPONENTS,
    DEFAULT_CANVAS_PIXELS,
    FORMAT_COMFY,
    UNIT_DEMANDS,
    component_catalog,
    request_activations,
)
from modoforge_image_generation_minimax_h3_runtime.providers.canvas import (
    reference_canvas,
    request_pixels,
)
from modoforge_image_generation_minimax_h3_runtime.providers.lora import (
    LoraSelection,
    normalize_state_dict,
)
from modoforge_image_generation_minimax_h3_runtime.providers.request import (
    H3ImageGenerationRequest,
)
from modoforge_image_generation_minimax_h3_runtime.providers.weights import (
    load_comfy_transformer,
    load_text_encoder,
    load_transformer,
)

STYLE_ADAPTER_PREFIX = "style:"
PIPELINE_COLLECTION = "minimax-h3-image"


class H3ImageComponentStore:
    """Loads a model's selected components into shared diffusers components and runs requests against them.

    Loading only builds module shells bound to their weight files, official bf16 shards and
    ComfyUI-layout quantized files alike. The conditioner, the transformer and the VAE are
    units of one ``PhaseResidency``: each reaches the device when the pipeline first runs it
    and gives room back when a later phase needs it.
    """

    def __init__(self, *, models_root: Path, catalog: LoraCatalog) -> None:
        self.models_root = Path(models_root)
        self.catalog = catalog
        self.model: str | None = None
        self.device: str | None = None
        self.residency: PhaseResidency | None = None
        # role -> component id, as the component catalogue's ``select`` returns them.
        self.components: dict[str, str] = {}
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
        catalog = component_catalog(self.models_root)
        directories = {role: catalog.directory(name) for role, name in components.items()}
        transformer_id, text_encoder_id, vae_id = (components[role] for role in ("transformer", "text_encoder", "vae"))
        dtype = torch.bfloat16
        self.model, self.device = model, device
        self.components = dict(components)
        self.residency = PhaseResidency(device=device, plan=memory_plan, shared_gpu_memory=shared_gpu_memory)

        self.text_encoder = load_text_encoder(
            catalog.weight_files(text_encoder_id), directories["text_encoder_config"], device=device, dtype=dtype,
        )
        transformer_files = catalog.weight_files(transformer_id)
        if COMPONENTS[transformer_id]["format"] == FORMAT_COMFY:
            self.transformer = load_comfy_transformer(transformer_files[0], device=device, dtype=dtype)
        else:
            self.transformer = load_transformer(transformer_files, directories["transformer"], device=device, dtype=dtype)
        # bf16 as the released pipeline loads it; diffusers pins the VAE's fp32-sensitive parts.
        self.vae = stream_diffusers_model(
            diffusers.AutoencoderKLMiniMaxH3Image, directories["vae"], catalog.weight_files(vae_id),
            compute_dtype=dtype, device=device,
        )
        # A server is admitted on the default request; every request is then admitted on its own canvas and references.
        estimates = request_activations(self.components, pixels=DEFAULT_CANVAS_PIXELS)
        # Units register in pipeline order: encoding, denoising, decoding.
        for name, module, component_id in (
            ("text_encoder", self.text_encoder, text_encoder_id), ("transformer", self.transformer, transformer_id),
            ("vae", self.vae, vae_id),
        ):
            self.residency.add(
                name, module, demand=UNIT_DEMANDS[name], activation_bytes=estimates[name],
                declaration=COMPONENTS[component_id],
            )
        tokenizer = transformers.AutoTokenizer.from_pretrained(directories["tokenizer"])
        processor = transformers.Qwen3VLProcessor.from_pretrained(directories["processor"])
        scheduler = diffusers.MiniMaxH3Scheduler.from_pretrained(directories["scheduler"])

        self.manager = diffusers.ComponentsManager()
        self.pipeline = diffusers.ModularPipeline.from_pretrained(
            directories["pipeline_index"], components_manager=self.manager, collection=PIPELINE_COLLECTION,
        )
        self.pipeline.update_components(
            transformer=self.transformer, text_encoder=self.text_encoder, vae=self.vae,
            tokenizer=tokenizer, processor=processor, scheduler=scheduler,
        )
        if attention_backend != "sdpa":
            self.transformer.set_attention_backend(attention_backend)

    def plan_placement(self) -> dict[str, Any]:
        """Residency the default request gets on this device; fails when the requested memory plan cannot hold it."""
        return self.residency.preview()

    def warm(self) -> None:
        """Load the transformer now, so a server is ready (and has failed, if it must) before its first request."""
        self.residency.activate("transformer")

    def attach_loras(self, selections: Sequence[LoraSelection]) -> None:
        self.adapters = {}
        for selection in selections:
            record, _status = self.catalog.record(selection.id)
            name = f"{STYLE_ADAPTER_PREFIX}{record.id}"
            state_dict = normalize_state_dict(*self._load_state_dict(self.catalog.file_path(record)))
            try:
                self.transformer.load_lora_adapter(state_dict, prefix="transformer", adapter_name=name)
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

    def run(self, request: H3ImageGenerationRequest) -> dict[str, Any]:
        torch = self._import("torch")
        images = [self._load_image(path) for path in request.references]
        # An edit without an explicit canvas follows its first reference at the tier's area.
        canvas = request.canvas or reference_canvas(*images[0].size, request.canvas_pixels)
        kwargs: dict[str, Any] = {"prompt": request.prompt, "height": canvas[0], "width": canvas[1], "output": "images"}
        if images:
            kwargs["image"] = images
        generator = torch.Generator(device="cpu")
        seed = request.seed if request.seed is not None else int.from_bytes(os.urandom(4), "little")
        kwargs["generator"] = generator
        if request.loras:
            scales = {f"{STYLE_ADAPTER_PREFIX}{selection.id}": selection.scale for selection in request.loras}
            self.adapters = {name: scales.get(name, scale) for name, scale in self.adapters.items()}
            self._apply_adapter_weights()
        pixels, reference_pixels, vision_pixels = request_pixels(canvas, [image.size for image in images])
        estimates = request_activations(
            self.components, pixels=pixels, reference_pixels=reference_pixels, vision_pixels=vision_pixels,
        )

        def attempt() -> Any:
            # A request run again after it ran out of device memory starts from the same noise.
            generator.manual_seed(seed)
            try:
                return self.pipeline(**kwargs)
            except Exception as exc:
                raise ProviderExecutionError(
                    f"MiniMax-H3-Image generation failed: {exc}", reason="generation_failed",
                ) from exc

        result = self.residency.run(lambda _environment: estimates, attempt)
        image = result[0]
        self._save_image(image, request.output)
        return {
            "seed": seed, "width": image.width, "height": image.height,
            "warnings": list(self.residency.warnings),
        }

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

    @staticmethod
    def _load_image(path: Path) -> Any:
        from PIL import Image, ImageOps

        path = Path(path)
        if not path.is_file():
            raise InvalidArgumentError(f"reference image does not exist: {path}", reason="reference_missing")
        # Upright, as the pipeline reads it: the canvas of an edit follows this size.
        return ImageOps.exif_transpose(Image.open(path)).convert("RGB")

    def close(self) -> None:
        self.pipeline = None
        self.manager = None
        self.transformer = None
        self.text_encoder = None
        self.vae = None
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
                f"{name} is required for MiniMax-H3-Image inference", reason=f"{name}_missing",
            ) from exc

    def _load_state_dict(self, path: Path) -> tuple[dict[str, Any], dict[str, str]]:
        safetensors = self._import("safetensors.torch")
        _header, metadata = read_safetensors_header(path)
        return dict(safetensors.load_file(str(path))), metadata


__all__ = ["PIPELINE_COLLECTION", "H3ImageComponentStore"]

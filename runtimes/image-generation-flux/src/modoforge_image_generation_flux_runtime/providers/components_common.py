"""Shared machinery of the FLUX component stores: lazy imports, weight loading, LoRAs, images.

Everything heavy (torch, diffusers, transformers, Pillow) is imported inside methods so
the runtime CLI and tests import these modules without the inference stack. Engines never
touch pipelines directly; they call a store.

Loading a model's components only builds module shells bound to their weight files. The prompt upsampler,
the text encoder, the transformer and the VAE are units of one ``PhaseResidency``: each
reaches the device when the pipeline first runs it and gives room back when a later phase
needs it. LoRAs attach after loading; adapters follow their unit on and off the device.
"""

from __future__ import annotations

import importlib
import json
import os
import re
import tempfile
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from modoforge_runtime_common.block_stream import stream_diffusers_model
from modoforge_runtime_common.comfy_quant import (
    FORMAT_FP8,
    FORMAT_INT8,
    FORMAT_NVFP4,
    FORMAT_W4A8,
    kernel_report,
)
from modoforge_runtime_common.lora import LoraCatalog
from modoforge_runtime_common.memory_env import MemoryEnvironment
from modoforge_runtime_common.memory_plan import fitting_tile
from modoforge_runtime_common.phase_residency import PhaseResidency

from modoforge_image_generation_flux_runtime.errors import (
    InvalidArgumentError,
    MissingDependencyError,
    ProviderExecutionError,
)
from modoforge_image_generation_flux_runtime.manifest import (
    COMPONENTS,
    DEFAULT_CANVAS_PIXELS,
    FAMILY_FLUX2,
    FAMILY_FLUX3,
    FORMAT_COMFY,
    MODELS_BY_ID,
    QUANT_FP4_MIXED,
    QUANT_FP8_MIXED,
    QUANT_INT8,
    QUANT_NVFP4,
    QUANT_W4A8,
    UNIT_DEMANDS,
    component_catalog,
    request_activations,
)
from modoforge_image_generation_flux_runtime.providers.lora import LoraSelection
from modoforge_image_generation_flux_runtime.providers.weights import (
    load_text_encoder,
    load_transformer,
)

STYLE_ADAPTER_PREFIX = "style:"
# Pixels the pipeline keeps of a reference image; FLUX 3 keeps a lone reference larger.
REFERENCE_PIXELS = 1024 * 1024
LONE_REFERENCE_PIXELS = {FAMILY_FLUX2: 1024 * 1024, FAMILY_FLUX3: 4 * 1024 * 1024}
VAE_DOWNSCALE = 8
_THINK_PATTERN = re.compile(r"<think>.*?</think>", re.DOTALL)
# Manifest quantization label -> comfy_quant descriptor formats the file is made of.
KERNEL_FORMATS = {
    QUANT_INT8: (FORMAT_INT8,), QUANT_NVFP4: (FORMAT_NVFP4,), QUANT_W4A8: (FORMAT_W4A8,),
    QUANT_FP8_MIXED: (FORMAT_FP8, FORMAT_NVFP4), QUANT_FP4_MIXED: (FORMAT_NVFP4, FORMAT_FP8),
}


class FluxComponentStore:
    """Common state and helpers; ``load_components`` and ``run`` live in the family stores."""

    def __init__(self, *, models_root: Path, catalog: LoraCatalog) -> None:
        self.models_root = Path(models_root)
        self.catalog = catalog
        self.model: str | None = None
        self.family: str | None = None
        self.workflow: str | None = None
        self.distilled = False
        self.device: str | None = None
        # role -> component id, as the component catalogue's ``select`` returns them.
        self.components: dict[str, str] = {}
        self.residency: PhaseResidency | None = None
        self.pipeline: Any = None
        self.transformer: Any = None
        self.text_encoder: Any = None
        self.vae: Any = None
        self.adapters: dict[str, float] = {}
        self.kernel_info: dict[str, Any] | None = None
        self.warnings: list[str] = []

    def begin(self, *, model: str, components: Mapping[str, str], device: str, memory_plan: str, shared_gpu_memory: int) -> None:
        """Reset the store for ``model`` and its selected ``components``; the family store then adds its units in pipeline order."""
        spec = MODELS_BY_ID[model]
        self.model, self.family, self.workflow, self.device = model, str(spec["family"]), str(spec["workflow"]), device
        self.distilled = bool(spec["distilled"])
        self.components = dict(components)
        self.warnings = []
        if any(COMPONENTS[name]["format"] == FORMAT_COMFY for name in components.values()):
            self._check_kernels(components.values())
        self.residency = PhaseResidency(device=device, plan=memory_plan, shared_gpu_memory=shared_gpu_memory)

    def add_pipeline_units(self, *, dtype: Any, vae_dtype: Any) -> None:
        """Bind the text encoder, the DiT and the VAE to their files and register them as the encode, denoise and decode units."""
        diffusers = self._import("diffusers")
        catalog = component_catalog(self.models_root)
        transformer_id, text_encoder_id, vae_id = (self.components[role] for role in ("transformer", "text_encoder", "vae"))
        encoder_spec = COMPONENTS[text_encoder_id]
        try:
            self.text_encoder = load_text_encoder(
                catalog.weight_files(text_encoder_id), catalog.directory(text_encoder_id),
                model_type=str(encoder_spec["model_type"]), keep_layers=int(encoder_spec["keep_layers"]),
                device=self.device, dtype=dtype,
            )
            self.transformer = load_transformer(
                catalog.weight_files(transformer_id), catalog.directory(transformer_id),
                family=self.family, device=self.device, dtype=dtype,
            )
        except (KeyError, ValueError, TypeError) as exc:
            raise ProviderExecutionError(
                f"model {self.model!r} weights do not match the model layout: {exc}", reason="weights_invalid",
            ) from exc
        self.vae = stream_diffusers_model(
            diffusers.AutoencoderKLFlux2, catalog.directory(vae_id), catalog.weight_files(vae_id),
            compute_dtype=vae_dtype, device=self.device,
        )
        estimates = self.size_request(DEFAULT_CANVAS_PIXELS, (), self.residency.environment)
        for role, module in (("text_encoder", self.text_encoder), ("transformer", self.transformer), ("vae", self.vae)):
            self.residency.add(
                role, module, demand=UNIT_DEMANDS[role], activation_bytes=estimates[role],
                declaration=COMPONENTS[self.components[role]],
            )

    def size_request(self, pixels: int, reference_pixels: Sequence[int], environment: MemoryEnvironment) -> dict[str, int]:
        """Activation estimates for a ``pixels`` canvas edited from images of ``reference_pixels``.

        The VAE works in the largest tiles that fit when a frame does not.
        """
        decode = COMPONENTS[self.components["vae"]]["memory"]
        limit = LONE_REFERENCE_PIXELS[self.family] if len(reference_pixels) == 1 else REFERENCE_PIXELS
        kept = [min(size, limit) for size in reference_pixels]
        # A VAE that ran out of device memory before has that much less room for a frame.
        room = environment.device_bytes - self.vae.block_streamer.fixed_bytes - self.residency.shortfall("vae")
        frame = max([pixels, *kept])
        self.vae.use_tiling = decode["activation_per_pixel"] * frame > room
        if self.vae.use_tiling:
            side = fitting_tile(decode["tile_sides"], decode["activation_per_pixel"], room)
            self.vae.tile_sample_min_size, self.vae.tile_latent_min_size = side, side // VAE_DOWNSCALE
            frame = side * side
        return request_activations(self.components, pixels=pixels, reference_pixels=kept, frame_pixels=frame)

    def _check_kernels(self, components: Iterable[str]) -> None:
        try:
            self.kernel_info = kernel_report()
        except ImportError as exc:
            raise MissingDependencyError(
                "comfy-kitchen is required for the quantized FLUX components", reason="comfy_kitchen_missing",
            ) from exc
        if not self.kernel_info["backends"].get("cuda"):
            self.warnings.append(
                "comfy-kitchen CUDA backend is unavailable (needs a cu130 torch build); "
                "quantized linears fall back to slower backends"
            )
        used = {
            fmt for name in components if COMPONENTS[name]["format"] == FORMAT_COMFY
            for fmt in KERNEL_FORMATS[str(COMPONENTS[name]["quantization"])]
        }
        fallback = sorted(used & set(self.kernel_info["fallback"]))
        if fallback:
            self.warnings.append(f"this GPU lacks native kernels for {', '.join(fallback)}; those linears dequantize per matmul")

    def plan_placement(self) -> dict[str, Any]:
        """Residency one request gets on this device; fails when the requested memory plan cannot hold it."""
        return self.residency.preview()

    def warm(self) -> None:
        """Load the transformer now, so a server is ready (and has failed, if it must) before its first request."""
        self.residency.activate("transformer")

    def request_warnings(self) -> list[str]:
        """What the selected components' kernels and the current request's placement cost without failing."""
        return [*self.warnings, *self.residency.warnings]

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

    def reweight_loras(self, selections: Sequence[LoraSelection]) -> None:
        if not selections:
            return
        scales = {f"{STYLE_ADAPTER_PREFIX}{selection.id}": selection.scale for selection in selections}
        self.adapters = {name: scales.get(name, scale) for name, scale in self.adapters.items()}
        self._apply_adapter_weights()

    def _apply_adapter_weights(self) -> None:
        if self.adapters:
            self.pipeline.set_adapters(list(self.adapters), list(self.adapters.values()))

    def make_generator(self, seed: int | None) -> tuple[Any, int]:
        torch = self._import("torch")
        resolved = seed if seed is not None else int.from_bytes(os.urandom(4), "little")
        generator = torch.Generator(device="cpu")
        generator.manual_seed(resolved)
        return generator, resolved

    def save_image(self, image: Any, output: Path) -> None:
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
    def load_image(path: Path) -> Any:
        from PIL import Image

        path = Path(path)
        if not path.is_file():
            raise InvalidArgumentError(f"reference image does not exist: {path}", reason="reference_missing")
        return Image.open(path).convert("RGB")

    def close(self) -> None:
        self.pipeline = None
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
                f"{name} is required for FLUX inference", reason=f"{name}_missing",
            ) from exc


def read_json(path: Path) -> dict[str, Any]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ProviderExecutionError(f"{path} does not hold a JSON object", reason="component_invalid")
    return payload


def strip_thinking(text: str) -> str:
    return _THINK_PATTERN.sub("", text).strip()


__all__ = ["FluxComponentStore", "STYLE_ADAPTER_PREFIX", "read_json", "strip_thinking"]

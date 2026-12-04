"""Provider and shared engine for the MOSS-Image models."""

from __future__ import annotations

import importlib.util
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from modoforge_image_generation_moss_image_runtime.errors import (
    InvalidArgumentError,
    MissingDependencyError,
)
from modoforge_image_generation_moss_image_runtime.manifest import (
    DEFAULT_GUIDANCE_SCALE,
    DEFAULT_STEPS,
    DEFAULT_UNCOND_SKIP_LAYERS,
    MODELS_BY_ID,
    PROVIDER,
    TRANSFORMER_DEPTH,
    component_catalog,
)
from modoforge_image_generation_moss_image_runtime.param import SKIP_LAYERS_NONE
from modoforge_image_generation_moss_image_runtime.providers.canvas import (
    resolve_canvas,
)
from modoforge_image_generation_moss_image_runtime.providers.components import (
    MossImageComponentStore,
)
from modoforge_image_generation_moss_image_runtime.providers.layout import (
    load_layout_file,
    parse_layout_prompt,
)
from modoforge_image_generation_moss_image_runtime.providers.lora import (
    LoraSelection,
    check_model_compatibility,
    lora_catalog,
    parse_lora_selections,
)
from modoforge_image_generation_moss_image_runtime.providers.request import (
    MossImageGenerationRequest,
)
from modoforge_image_generation_moss_image_runtime.runtime import RUNTIME

INFERENCE_MODULES = ("torch", "diffusers", "transformers", "safetensors", "accelerate", "peft", "comfy_kitchen", "PIL")


class MossImageProvider:
    """One provider over both models; Base and SFT share the sampler."""

    name = PROVIDER

    def generate(
        self,
        *,
        model: str,
        component_options: Mapping[str, Any],
        device: str,
        output: Path,
        memory_plan: str,
        prompt_enhancer: str,
        shared_gpu_memory: int = 0,
        prompt: str | None = None,
        layout: str | None = None,
        loras: tuple[str, ...] | None = None,
        negative_prompt: str | None = None,
        height: int | None = None,
        width: int | None = None,
        aspect_ratio: str | None = None,
        resolution_tier: str | None = None,
        seed: int | None = None,
        num_inference_steps: int | None = None,
        guidance_scale: float | None = None,
        uncond_skip_layers: str | None = None,
        slg_layers: str | None = None,
        slg_scale: float | None = None,
    ) -> dict[str, Any]:
        selections = parse_lora_selections(loras)
        engine = self.create_engine(
            model=model, component_options=component_options, device=device, memory_plan=memory_plan,
            shared_gpu_memory=shared_gpu_memory, prompt_enhancer=prompt_enhancer, loras=selections,
        )
        try:
            engine.preload()
            return engine.generate(
                prompt=prompt, output=output, layout=layout, negative_prompt=negative_prompt,
                height=height, width=width, aspect_ratio=aspect_ratio, resolution_tier=resolution_tier,
                seed=seed, num_inference_steps=num_inference_steps, guidance_scale=guidance_scale,
                uncond_skip_layers=uncond_skip_layers, slg_layers=slg_layers, slg_scale=slg_scale,
                loras=selections,
            )
        finally:
            engine.close()

    def create_engine(
        self,
        *,
        model: str,
        component_options: Mapping[str, Any],
        device: str,
        memory_plan: str,
        prompt_enhancer: str,
        shared_gpu_memory: int = 0,
        loras: tuple[LoraSelection, ...] = (),
        store: MossImageComponentStore | None = None,
    ) -> MossImageEngine:
        if store is None:
            store = MossImageComponentStore(models_root=RUNTIME.models_root, catalog=lora_catalog())
        return MossImageEngine(
            provider=self, model=model, component_options=component_options, device=device,
            memory_plan=memory_plan, shared_gpu_memory=shared_gpu_memory, prompt_enhancer=prompt_enhancer,
            loras=loras, store=store,
        )

    def health_check(self) -> tuple[bool, str]:
        missing = [name for name in INFERENCE_MODULES if importlib.util.find_spec(name) is None]
        if missing:
            return False, f"missing: {', '.join(missing)}"
        catalog = component_catalog(RUNTIME.models_root)
        ready = [model_id for model_id in MODELS_BY_ID if catalog.model_ready(model_id)]
        if not ready:
            return False, "no model has its weights; run `models pull --model <model>`"
        return True, f"models ready: {', '.join(ready)}"


class MossImageEngine:
    """A model's selected components preloaded with composable LoRAs, shared by CLI and Server."""

    def __init__(
        self,
        *,
        provider: MossImageProvider,
        model: str,
        component_options: Mapping[str, Any],
        device: str,
        memory_plan: str,
        prompt_enhancer: str,
        loras: tuple[LoraSelection, ...],
        store: MossImageComponentStore,
        shared_gpu_memory: int = 0,
    ) -> None:
        # The options as completed by the model's defaults, and the components they select by role.
        self.component_options, self.components = component_catalog(RUNTIME.models_root).select(model, component_options)
        self.provider = provider
        self.model = model
        self.workflow = str(MODELS_BY_ID[model]["workflow"])
        self.device = device
        self.memory_plan = memory_plan
        self.shared_gpu_memory = shared_gpu_memory
        self.prompt_enhancer = prompt_enhancer
        self.loras = loras
        self.store = store
        self.placement: dict[str, Any] = {}
        self.preloaded = False
        self.closed = False

    @property
    def dtype_name(self) -> str:
        return "bfloat16"

    def preload(self) -> None:
        component_catalog(RUNTIME.models_root).require(self.model, self.components.values())
        self._check_loras(self.loras)
        self.store.load_components(
            model=self.model, components=self.components, device=self.device, memory_plan=self.memory_plan,
            shared_gpu_memory=self.shared_gpu_memory, prompt_enhancer=self.prompt_enhancer,
        )
        self.store.attach_loras(self.loras)
        self.placement = self.store.plan_placement()
        self.preloaded = True

    def warm(self) -> None:
        """Load the transformer ahead of the first request; a single generation loads each component on first use."""
        self.store.warm()

    def generate(
        self,
        *,
        prompt: str | None,
        output: Path,
        layout: str | None = None,
        negative_prompt: str | None = None,
        height: int | None = None,
        width: int | None = None,
        aspect_ratio: str | None = None,
        resolution_tier: str | None = None,
        seed: int | None = None,
        num_inference_steps: int | None = None,
        guidance_scale: float | None = None,
        uncond_skip_layers: str | None = None,
        slg_layers: str | None = None,
        slg_scale: float | None = None,
        loras: tuple[Any, ...] | None = None,
    ) -> dict[str, Any]:
        if not self.preloaded:
            raise InvalidArgumentError("engine is not preloaded", reason="engine_not_ready")
        request = self.build_request(
            prompt=prompt, output=output, layout=layout, negative_prompt=negative_prompt,
            height=height, width=width, aspect_ratio=aspect_ratio, resolution_tier=resolution_tier,
            seed=seed, num_inference_steps=num_inference_steps, guidance_scale=guidance_scale,
            uncond_skip_layers=uncond_skip_layers, slg_layers=slg_layers, slg_scale=slg_scale, loras=loras,
        )
        result = self.store.run(request)
        return {
            "provider": self.provider.name,
            "model": self.model,
            **self.component_options,
            "components": self.components,
            "workflow": self.workflow,
            "output_path": str(request.output),
            "layout": request.layout,
            "num_inference_steps": request.num_inference_steps,
            "guidance_scale": request.guidance_scale,
            "uncond_skip_layers": list(request.uncond_skip_layers),
            "slg_layers": list(request.slg_layers),
            "slg_scale": request.slg_scale,
            "loras": [{"id": selection.id, "scale": selection.scale} for selection in request.loras],
            **(result or {}),
        }

    def validate_generation_options(
        self,
        *,
        prompt: str | None = None,
        layout: str | None = None,
        negative_prompt: str | None = None,
        height: int | None = None,
        width: int | None = None,
        aspect_ratio: str | None = None,
        resolution_tier: str | None = None,
        seed: int | None = None,
        num_inference_steps: int | None = None,
        guidance_scale: float | None = None,
        uncond_skip_layers: str | None = None,
        slg_layers: str | None = None,
        slg_scale: float | None = None,
        loras: tuple[Any, ...] | None = None,
    ) -> None:
        self.build_request(
            prompt=prompt if prompt is not None else "validation", output=Path("/dev/null"), layout=layout,
            negative_prompt=negative_prompt, height=height, width=width, aspect_ratio=aspect_ratio,
            resolution_tier=resolution_tier, seed=seed, num_inference_steps=num_inference_steps,
            guidance_scale=guidance_scale, uncond_skip_layers=uncond_skip_layers, slg_layers=slg_layers,
            slg_scale=slg_scale, loras=loras,
        )

    def build_request(
        self,
        *,
        prompt: str | None,
        output: Path,
        layout: str | None,
        negative_prompt: str | None,
        height: int | None,
        width: int | None,
        aspect_ratio: str | None,
        resolution_tier: str | None,
        seed: int | None,
        num_inference_steps: int | None,
        guidance_scale: float | None,
        uncond_skip_layers: str | None,
        slg_layers: str | None,
        slg_scale: float | None,
        loras: tuple[Any, ...] | None,
    ) -> MossImageGenerationRequest:
        text, is_layout, pinned_canvas = self._resolve_prompt(prompt, layout)
        if pinned_canvas is not None:
            if (height, width) not in ((None, None), pinned_canvas) or aspect_ratio is not None:
                raise InvalidArgumentError(
                    f"the layout draft fixes the canvas to {pinned_canvas[1]}x{pinned_canvas[0]}; "
                    "drop height/width/aspect_ratio or match them",
                    reason="canvas_conflict",
                )
            height, width = pinned_canvas
        canvas = resolve_canvas(height=height, width=width, aspect_ratio=aspect_ratio, resolution_tier=resolution_tier)
        steps, scale = self._resolve_sampler(
            negative_prompt=negative_prompt, num_inference_steps=num_inference_steps, guidance_scale=guidance_scale,
        )
        skip_layers = self._parse_layers(uncond_skip_layers, DEFAULT_UNCOND_SKIP_LAYERS, "uncond_skip_layers")
        slg = self._parse_layers(slg_layers, (), "slg_layers")
        slg_strength = 0.0 if slg_scale is None else float(slg_scale)
        if slg_strength < 0:
            raise InvalidArgumentError("slg_scale must be non-negative", reason="guidance_invalid")
        if bool(slg) != (slg_strength > 0):
            raise InvalidArgumentError("slg_layers and a positive slg_scale must be passed together", reason="guidance_invalid")
        selections = parse_lora_selections(loras) if loras is not None else self.loras
        unknown = sorted({selection.id for selection in selections} - {selection.id for selection in self.loras})
        if unknown:
            raise InvalidArgumentError(
                f"LoRAs {unknown} were not preloaded; restart with --lora to add them", reason="lora_not_preloaded",
            )
        if seed is not None and seed < 0:
            raise InvalidArgumentError("seed must be non-negative", reason="seed_invalid")
        return MossImageGenerationRequest(
            prompt=text,
            output=Path(output),
            workflow=self.workflow,
            canvas=canvas,
            seed=seed,
            negative_prompt=negative_prompt or "",
            guidance_scale=scale,
            num_inference_steps=steps,
            uncond_skip_layers=skip_layers,
            slg_layers=slg,
            slg_scale=slg_strength,
            layout=is_layout,
            loras=selections,
        )

    @staticmethod
    def _resolve_prompt(prompt: str | None, layout: str | None) -> tuple[str, bool, tuple[int, int] | None]:
        """Return ``(model prompt, is_layout, canvas pinned by a layout draft)``."""
        text = (prompt or "").strip()
        if layout is not None:
            if text:
                raise InvalidArgumentError(
                    "pass either a prompt or a layout file; the scene description belongs in summary.caption",
                    reason="prompt_conflict",
                )
            compiled = load_layout_file(Path(layout))
            return compiled.prompt, True, compiled.canvas
        if not text:
            raise InvalidArgumentError("prompt must not be empty", reason="prompt_required")
        compiled = parse_layout_prompt(text)
        if compiled is not None:
            return compiled.prompt, True, compiled.canvas
        return text, False, None

    def _resolve_sampler(
        self,
        *,
        negative_prompt: str | None,
        num_inference_steps: int | None,
        guidance_scale: float | None,
    ) -> tuple[int, float]:
        steps = DEFAULT_STEPS if num_inference_steps is None else int(num_inference_steps)
        if steps < 1:
            raise InvalidArgumentError("num_inference_steps must be positive", reason="inference_steps_invalid")
        scale = DEFAULT_GUIDANCE_SCALE if guidance_scale is None else float(guidance_scale)
        if scale < 0:
            raise InvalidArgumentError("guidance_scale must be non-negative", reason="guidance_invalid")
        if negative_prompt is not None and scale == 1.0:
            raise InvalidArgumentError(
                "negative_prompt needs a guidance_scale other than 1 (guidance disabled)", reason="guidance_invalid",
            )
        return steps, scale

    @staticmethod
    def _parse_layers(value: str | None, default: tuple[int, ...], name: str) -> tuple[int, ...]:
        if value is None:
            return default
        text = value.strip().lower()
        if not text or text == SKIP_LAYERS_NONE:
            return ()
        layers: list[int] = []
        for part in text.split(","):
            try:
                index = int(part.strip())
            except ValueError as exc:
                raise InvalidArgumentError(f"{name} must list integer block indices", reason="skip_layers_invalid") from exc
            if not 0 <= index < TRANSFORMER_DEPTH:
                raise InvalidArgumentError(
                    f"{name} indices must be in [0, {TRANSFORMER_DEPTH}); got {index}", reason="skip_layers_invalid",
                )
            if index not in layers:
                layers.append(index)
        return tuple(layers)

    def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        self.store.close()

    def _check_loras(self, selections: tuple[LoraSelection, ...]) -> None:
        catalog = self.store.catalog
        for selection in selections:
            record, _status = catalog.record(selection.id)
            if record.role != "composable":
                raise InvalidArgumentError(
                    f"LoRA {selection.id!r} has role {record.role!r}; only composable LoRAs can be selected with --lora",
                    reason="lora_role_invalid",
                )
            if not catalog.downloaded(record):
                raise MissingDependencyError(
                    f"LoRA {selection.id!r} is not downloaded; run `loras pull --id {selection.id}`",
                    reason="lora_not_downloaded",
                )
            marker = catalog.marker(record.id) or {}
            check_model_compatibility(
                record=record, analysis=marker.get("analysis") or {},
                workflow=self.workflow,
            )


__all__ = ["INFERENCE_MODULES", "MossImageEngine", "MossImageProvider"]

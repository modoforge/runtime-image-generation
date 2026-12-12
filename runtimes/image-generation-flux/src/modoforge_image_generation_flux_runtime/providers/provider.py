"""Provider and engine for the FLUX.2 [klein] and FLUX 3 Image Klein models.

One provider over every model; the model's ``family`` selects the engine (component
store + sampler contract) and its ``distilled`` flag fixes the sampler inside that family.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from modoforge_runtime_common.component_engine import (
    ComponentEngineBase,
    check_component_runtime_health,
    validate_seed,
)
from modoforge_runtime_common.errors import InvalidArgumentError
from modoforge_image_generation_flux_runtime.manifest import (
    FAMILY_FLUX2,
    FLUX2_BASE_DEFAULT_GUIDANCE,
    FLUX2_BASE_DEFAULT_STEPS,
    FLUX2_DISTILLED_STEPS,
    FLUX3_BASE_DEFAULT_GUIDANCE,
    FLUX3_BASE_DEFAULT_STEPS,
    FLUX3_DISTILLED_DEFAULT_STEPS,
    FLUX3_DISTILLED_STEP_RANGE,
    MODELS_BY_ID,
    PROMPT_ENHANCER_OFF,
    PROVIDER,
    component_catalog,
)
from modoforge_image_generation_flux_runtime.providers.boxes import parse_boxes
from modoforge_image_generation_flux_runtime.providers.canvas import (
    resolve_canvas,
    validate_references,
)
from modoforge_image_generation_flux_runtime.providers.components_common import (
    FluxComponentStore,
)
from modoforge_image_generation_flux_runtime.providers.components_flux2 import (
    Flux2KleinComponentStore,
)
from modoforge_image_generation_flux_runtime.providers.components_flux3 import (
    Flux3KleinComponentStore,
)
from modoforge_image_generation_flux_runtime.providers.lora import (
    LoraSelection,
    check_model_compatibility,
    lora_catalog,
    parse_lora_selections,
)
from modoforge_image_generation_flux_runtime.providers.request import (
    FluxGenerationRequest,
)
from modoforge_image_generation_flux_runtime.runtime import RUNTIME

INFERENCE_MODULES = ("torch", "diffusers", "transformers", "accelerate", "safetensors", "PIL")


class FluxProvider:
    """One provider over every model; ``family`` picks the engine, ``distilled`` the sampler."""

    name = PROVIDER

    def generate(
        self,
        *,
        model: str,
        component_options: Mapping[str, Any],
        device: str,
        prompt: str,
        output: Path,
        memory_plan: str,
        shared_gpu_memory: int = 0,
        loras: tuple[str, ...] | None = None,
        references: tuple[str, ...] | None = None,
        boxes: tuple[Any, ...] | None = None,
        negative_prompt: str | None = None,
        height: int | None = None,
        width: int | None = None,
        aspect_ratio: str | None = None,
        resolution_tier: str | None = None,
        seed: int | None = None,
        num_inference_steps: int | None = None,
        guidance_scale: float | None = None,
    ) -> dict[str, Any]:
        selections = parse_lora_selections(loras)
        engine = self.create_engine(
            model=model, component_options=component_options, device=device, memory_plan=memory_plan,
            shared_gpu_memory=shared_gpu_memory, loras=selections,
        )
        try:
            engine.preload()
            return engine.generate(
                prompt=prompt, output=output, references=references, boxes=boxes,
                negative_prompt=negative_prompt, height=height, width=width, aspect_ratio=aspect_ratio,
                resolution_tier=resolution_tier, seed=seed, num_inference_steps=num_inference_steps,
                guidance_scale=guidance_scale, loras=selections,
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
        shared_gpu_memory: int = 0,
        loras: tuple[LoraSelection, ...] = (),
        store: FluxComponentStore | None = None,
    ) -> FluxEngine:
        if store is None:
            store = self.create_store(model)
        return FluxEngine(
            provider=self, model=model, component_options=component_options, device=device,
            memory_plan=memory_plan, shared_gpu_memory=shared_gpu_memory, loras=loras, store=store,
        )

    def create_store(self, model: str) -> FluxComponentStore:
        if model not in MODELS_BY_ID:
            raise InvalidArgumentError(f"unknown model {model!r}", reason="unsupported_model")
        family = MODELS_BY_ID[model]["family"]
        store_class = Flux2KleinComponentStore if family == FAMILY_FLUX2 else Flux3KleinComponentStore
        return store_class(models_root=RUNTIME.models_root, catalog=lora_catalog())

    def health_check(self, *, environment_only: bool = False) -> tuple[bool, str]:
        return check_component_runtime_health(
            INFERENCE_MODULES,
            environment_only=environment_only,
            catalog=component_catalog(RUNTIME.models_root),
            model_ids=MODELS_BY_ID,
        )

    # Sampler contract -------------------------------------------------------------------

    def resolve_sampler(
        self,
        *,
        model: str,
        negative_prompt: str | None,
        num_inference_steps: int | None,
        guidance_scale: float | None,
        boxes: tuple[dict[str, Any], ...],
        prompt_enhancer: str,
    ) -> tuple[int, float | None]:
        """Return ``(steps, guidance_scale)`` or raise for options the model cannot honour."""
        spec = MODELS_BY_ID[model]
        distilled = bool(spec["distilled"])
        if spec["family"] == FAMILY_FLUX2:
            return _resolve_flux2_sampler(
                model=model, distilled=distilled, negative_prompt=negative_prompt,
                num_inference_steps=num_inference_steps, guidance_scale=guidance_scale, boxes=boxes,
            )
        return _resolve_flux3_sampler(
            model=model, distilled=distilled, negative_prompt=negative_prompt,
            num_inference_steps=num_inference_steps, guidance_scale=guidance_scale, boxes=boxes,
            prompt_enhancer=prompt_enhancer,
        )


def _resolve_flux2_sampler(
    *,
    model: str,
    distilled: bool,
    negative_prompt: str | None,
    num_inference_steps: int | None,
    guidance_scale: float | None,
    boxes: tuple[dict[str, Any], ...],
) -> tuple[int, float | None]:
    """FLUX.2 [klein]: distilled models sample 4 fixed steps; base guides against an empty negative."""
    if negative_prompt is not None:
        raise InvalidArgumentError(
            "FLUX.2 [klein] encodes a fixed empty negative prompt; negative_prompt needs flux3-klein-base",
            reason="negative_prompt_unsupported",
        )
    if boxes:
        raise InvalidArgumentError("layout boxes need a flux3-* model", reason="boxes_unsupported")
    if distilled:
        if guidance_scale is not None and guidance_scale != 1.0:
            raise InvalidArgumentError(
                f"model {model!r} is step-distilled and ignores guidance; guidance_scale needs a base model",
                reason="guidance_unsupported",
            )
        if num_inference_steps is not None and num_inference_steps != FLUX2_DISTILLED_STEPS:
            raise InvalidArgumentError(
                f"model {model!r} is distilled for num_inference_steps={FLUX2_DISTILLED_STEPS}",
                reason="inference_steps_fixed",
            )
        return FLUX2_DISTILLED_STEPS, None
    steps = FLUX2_BASE_DEFAULT_STEPS if num_inference_steps is None else num_inference_steps
    if steps < 1:
        raise InvalidArgumentError("num_inference_steps must be positive", reason="inference_steps_invalid")
    scale = FLUX2_BASE_DEFAULT_GUIDANCE if guidance_scale is None else float(guidance_scale)
    if scale < 1.0:
        raise InvalidArgumentError("guidance_scale must be at least 1", reason="guidance_invalid")
    return steps, scale


def _resolve_flux3_sampler(
    *,
    model: str,
    distilled: bool,
    negative_prompt: str | None,
    num_inference_steps: int | None,
    guidance_scale: float | None,
    boxes: tuple[dict[str, Any], ...],
    prompt_enhancer: str,
) -> tuple[int, float | None]:
    """FLUX 3 Image Klein: flow-map distilled 4-16 steps without guidance; base 50 steps with CFG."""
    if boxes and prompt_enhancer == PROMPT_ENHANCER_OFF:
        raise InvalidArgumentError(
            "layout boxes are written into the caption by the prompt upsampler; "
            "pass --prompt-enhancer official|abliterated with --box",
            reason="boxes_need_prompt_enhancer",
        )
    if distilled:
        if negative_prompt is not None or (guidance_scale is not None and guidance_scale != 1.0):
            raise InvalidArgumentError(
                f"model {model!r} is flow-map distilled and samples without guidance; "
                "negative_prompt and guidance_scale need the base model",
                reason="guidance_unsupported",
            )
        steps = FLUX3_DISTILLED_DEFAULT_STEPS if num_inference_steps is None else num_inference_steps
        low, high = FLUX3_DISTILLED_STEP_RANGE
        if not low <= steps <= high:
            raise InvalidArgumentError(
                f"model {model!r} samples {low}-{high} steps; got {steps}", reason="inference_steps_invalid",
            )
        return steps, None
    steps = FLUX3_BASE_DEFAULT_STEPS if num_inference_steps is None else num_inference_steps
    if steps < 1:
        raise InvalidArgumentError("num_inference_steps must be positive", reason="inference_steps_invalid")
    scale = FLUX3_BASE_DEFAULT_GUIDANCE if guidance_scale is None else float(guidance_scale)
    if scale < 1.0:
        raise InvalidArgumentError("guidance_scale must be at least 1", reason="guidance_invalid")
    if negative_prompt is not None and scale <= 1.0:
        raise InvalidArgumentError("negative_prompt needs guidance_scale above 1", reason="guidance_invalid")
    return steps, scale


class FluxEngine(ComponentEngineBase):
    """A model's selected components preloaded with composable LoRAs, shared by CLI and Server."""

    def __init__(
        self,
        *,
        provider: FluxProvider,
        model: str,
        component_options: Mapping[str, Any],
        device: str,
        memory_plan: str,
        loras: tuple[LoraSelection, ...],
        store: FluxComponentStore,
        shared_gpu_memory: int = 0,
    ) -> None:
        super().__init__(
            provider=provider, model=model, component_options=component_options, device=device,
            memory_plan=memory_plan, loras=loras, store=store, shared_gpu_memory=shared_gpu_memory,
        )
        spec = MODELS_BY_ID[model]
        self.family = str(spec["family"])
        self.workflow = str(spec["workflow"])
        self.distilled = bool(spec["distilled"])

    def _component_catalog(self) -> Any:
        return component_catalog(RUNTIME.models_root)

    def _check_lora_compatibility(self, *, record: Any, analysis: Mapping[str, Any]) -> None:
        check_model_compatibility(record=record, analysis=analysis, workflow=self.workflow)

    def generate(
        self,
        *,
        prompt: str,
        output: Path,
        references: tuple[str, ...] | None = None,
        boxes: tuple[Any, ...] | None = None,
        negative_prompt: str | None = None,
        height: int | None = None,
        width: int | None = None,
        aspect_ratio: str | None = None,
        resolution_tier: str | None = None,
        seed: int | None = None,
        num_inference_steps: int | None = None,
        guidance_scale: float | None = None,
        loras: tuple[Any, ...] | None = None,
    ) -> dict[str, Any]:
        self._require_preloaded()
        request = self.build_request(
            prompt=prompt, output=output, references=references, boxes=boxes, negative_prompt=negative_prompt,
            height=height, width=width, aspect_ratio=aspect_ratio, resolution_tier=resolution_tier,
            seed=seed, num_inference_steps=num_inference_steps, guidance_scale=guidance_scale, loras=loras,
        )
        result = self.store.run(request)
        return {
            "provider": self.provider.name,
            "model": self.model,
            **self.component_options,
            "components": self.components,
            "family": self.family,
            "workflow": self.workflow,
            "output_path": str(request.output),
            "num_inference_steps": request.num_inference_steps,
            "guidance_scale": request.guidance_scale,
            "references": [str(path) for path in request.references],
            "boxes": [dict(box) for box in request.boxes],
            "loras": [{"id": selection.id, "scale": selection.scale} for selection in request.loras],
            **(result or {}),
        }

    def validate_generation_options(
        self,
        *,
        references: tuple[str, ...] | None = None,
        boxes: tuple[Any, ...] | None = None,
        negative_prompt: str | None = None,
        height: int | None = None,
        width: int | None = None,
        aspect_ratio: str | None = None,
        resolution_tier: str | None = None,
        seed: int | None = None,
        num_inference_steps: int | None = None,
        guidance_scale: float | None = None,
        loras: tuple[Any, ...] | None = None,
    ) -> None:
        self.build_request(
            prompt="", output=Path("/dev/null"), references=references, boxes=boxes,
            negative_prompt=negative_prompt, height=height, width=width, aspect_ratio=aspect_ratio,
            resolution_tier=resolution_tier, seed=seed, num_inference_steps=num_inference_steps,
            guidance_scale=guidance_scale, loras=loras,
        )

    def build_request(
        self,
        *,
        prompt: str,
        output: Path,
        references: tuple[str, ...] | None,
        boxes: tuple[Any, ...] | None,
        negative_prompt: str | None,
        height: int | None,
        width: int | None,
        aspect_ratio: str | None,
        resolution_tier: str | None,
        seed: int | None,
        num_inference_steps: int | None,
        guidance_scale: float | None,
        loras: tuple[Any, ...] | None,
    ) -> FluxGenerationRequest:
        parsed_references = tuple(Path(str(reference)) for reference in (references or ()))
        validate_references(parsed_references)
        parsed_boxes = parse_boxes(boxes, reference_count=len(parsed_references))
        canvas = resolve_canvas(
            height=height, width=width, aspect_ratio=aspect_ratio, resolution_tier=resolution_tier,
            has_references=bool(parsed_references),
        )
        steps, scale = self.provider.resolve_sampler(
            model=self.model, negative_prompt=negative_prompt,
            num_inference_steps=num_inference_steps, guidance_scale=guidance_scale,
            boxes=parsed_boxes, prompt_enhancer=self.component_options["prompt_enhancer"],
        )
        selections = self._resolve_request_loras(loras, parse_lora_selections)
        validate_seed(seed)
        return FluxGenerationRequest(
            prompt=prompt,
            output=Path(output),
            workflow=self.workflow,
            canvas=canvas,
            seed=seed,
            num_inference_steps=steps,
            guidance_scale=scale,
            references=parsed_references,
            negative_prompt=negative_prompt,
            boxes=parsed_boxes,
            loras=selections,
        )


__all__ = ["FluxEngine", "FluxProvider", "INFERENCE_MODULES"]

"""Provider and engine for the MiniMax-H3-Image models."""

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
from modoforge_image_generation_minimax_h3_runtime.manifest import (
    MODELS_BY_ID,
    PDD_STEPS,
    PROVIDER,
    component_catalog,
)
from modoforge_image_generation_minimax_h3_runtime.providers.canvas import (
    resolve_canvas,
    validate_references,
)
from modoforge_image_generation_minimax_h3_runtime.providers.components import (
    H3ImageComponentStore,
)
from modoforge_image_generation_minimax_h3_runtime.providers.lora import (
    LoraSelection,
    check_model_compatibility,
    lora_catalog,
    parse_lora_selections,
)
from modoforge_image_generation_minimax_h3_runtime.providers.request import (
    H3ImageGenerationRequest,
)
from modoforge_image_generation_minimax_h3_runtime.runtime import RUNTIME

INFERENCE_MODULES = ("torch", "diffusers", "transformers", "safetensors", "PIL")


class MiniMaxH3ImageProvider:
    """One provider over both models; each samples the checkpoint's fixed distilled schedule."""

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
        attention_backend: str,
        shared_gpu_memory: int = 0,
        loras: tuple[str, ...] | None = None,
        references: tuple[str, ...] | None = None,
        height: int | None = None,
        width: int | None = None,
        aspect_ratio: str | None = None,
        resolution_tier: str | None = None,
        seed: int | None = None,
    ) -> dict[str, Any]:
        selections = parse_lora_selections(loras)
        engine = self.create_engine(
            model=model, component_options=component_options, device=device, memory_plan=memory_plan,
            shared_gpu_memory=shared_gpu_memory, attention_backend=attention_backend, loras=selections,
        )
        try:
            engine.preload()
            return engine.generate(
                prompt=prompt, output=output, references=references,
                height=height, width=width, aspect_ratio=aspect_ratio, resolution_tier=resolution_tier,
                seed=seed, loras=selections,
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
        attention_backend: str,
        shared_gpu_memory: int = 0,
        loras: tuple[LoraSelection, ...] = (),
        store: H3ImageComponentStore | None = None,
    ) -> H3ImageEngine:
        if store is None:
            store = H3ImageComponentStore(models_root=RUNTIME.models_root, catalog=lora_catalog())
        return H3ImageEngine(
            provider=self, model=model, component_options=component_options, device=device,
            memory_plan=memory_plan, shared_gpu_memory=shared_gpu_memory,
            attention_backend=attention_backend, loras=loras, store=store,
        )

    def health_check(self, *, environment_only: bool = False) -> tuple[bool, str]:
        return check_component_runtime_health(
            INFERENCE_MODULES,
            environment_only=environment_only,
            catalog=component_catalog(RUNTIME.models_root),
            model_ids=MODELS_BY_ID,
        )


class H3ImageEngine(ComponentEngineBase):
    """A model's selected components preloaded with composable LoRAs, shared by CLI and Server."""

    def __init__(
        self,
        *,
        provider: MiniMaxH3ImageProvider,
        model: str,
        component_options: Mapping[str, Any],
        device: str,
        memory_plan: str,
        attention_backend: str,
        loras: tuple[LoraSelection, ...],
        store: H3ImageComponentStore,
        shared_gpu_memory: int = 0,
    ) -> None:
        super().__init__(
            provider=provider, model=model, component_options=component_options, device=device,
            memory_plan=memory_plan, loras=loras, store=store, shared_gpu_memory=shared_gpu_memory,
        )
        spec = MODELS_BY_ID[model]
        self.workflow = str(spec["workflow"])
        self.pruned = bool(spec["pruned"])
        self.attention_backend = attention_backend

    def _component_catalog(self) -> Any:
        return component_catalog(RUNTIME.models_root)

    def _load_components_kwargs(self) -> dict[str, Any]:
        return {"attention_backend": self.attention_backend}

    def _check_lora_compatibility(self, *, record: Any, analysis: Mapping[str, Any]) -> None:
        check_model_compatibility(
            record=record, analysis=analysis, workflow=self.workflow, pruned=self.pruned,
        )

    def generate(
        self,
        *,
        prompt: str,
        output: Path,
        references: tuple[str, ...] | None = None,
        height: int | None = None,
        width: int | None = None,
        aspect_ratio: str | None = None,
        resolution_tier: str | None = None,
        seed: int | None = None,
        loras: tuple[Any, ...] | None = None,
    ) -> dict[str, Any]:
        self._require_preloaded()
        if not prompt:
            raise InvalidArgumentError("prompt must not be empty", reason="prompt_required")
        request = self.build_request(
            prompt=prompt, output=output, references=references,
            height=height, width=width, aspect_ratio=aspect_ratio, resolution_tier=resolution_tier,
            seed=seed, loras=loras,
        )
        result = self.store.run(request)
        return {
            "provider": self.provider.name,
            "model": self.model,
            **self.component_options,
            "components": self.components,
            "output_path": str(request.output),
            "num_inference_steps": PDD_STEPS,
            "references": [str(path) for path in request.references],
            "loras": [{"id": selection.id, "scale": selection.scale} for selection in request.loras],
            **(result or {}),
        }

    def validate_generation_options(
        self,
        *,
        references: tuple[str, ...] | None = None,
        height: int | None = None,
        width: int | None = None,
        aspect_ratio: str | None = None,
        resolution_tier: str | None = None,
        seed: int | None = None,
        loras: tuple[Any, ...] | None = None,
    ) -> None:
        self.build_request(
            prompt="", output=Path("/dev/null"), references=references,
            height=height, width=width, aspect_ratio=aspect_ratio, resolution_tier=resolution_tier,
            seed=seed, loras=loras,
        )

    def build_request(
        self,
        *,
        prompt: str,
        output: Path,
        references: tuple[str, ...] | None,
        height: int | None,
        width: int | None,
        aspect_ratio: str | None,
        resolution_tier: str | None,
        seed: int | None,
        loras: tuple[Any, ...] | None,
    ) -> H3ImageGenerationRequest:
        parsed_references = tuple(Path(str(reference)) for reference in (references or ()))
        validate_references(parsed_references)
        canvas, canvas_pixels = resolve_canvas(
            height=height, width=width, aspect_ratio=aspect_ratio, resolution_tier=resolution_tier,
            has_references=bool(parsed_references),
        )
        selections = self._resolve_request_loras(loras, parse_lora_selections)
        validate_seed(seed)
        return H3ImageGenerationRequest(
            prompt=prompt,
            output=Path(output),
            canvas=canvas,
            canvas_pixels=canvas_pixels,
            seed=seed,
            references=parsed_references,
            loras=selections,
        )


__all__ = ["H3ImageEngine", "MiniMaxH3ImageProvider"]

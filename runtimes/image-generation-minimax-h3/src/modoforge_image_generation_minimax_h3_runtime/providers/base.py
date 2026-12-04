"""Provider and shared engine for the MiniMax-H3-Image models."""

from __future__ import annotations

import importlib.util
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from modoforge_image_generation_minimax_h3_runtime.errors import (
    InvalidArgumentError,
    MissingDependencyError,
)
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

    def health_check(self) -> tuple[bool, str]:
        missing = [
            name for name in ("torch", "diffusers", "transformers", "safetensors", "PIL")
            if importlib.util.find_spec(name) is None
        ]
        if missing:
            return False, f"missing: {', '.join(missing)}"
        catalog = component_catalog(RUNTIME.models_root)
        ready = [model_id for model_id in MODELS_BY_ID if catalog.model_ready(model_id)]
        if not ready:
            return False, "no model has its weights; run `models pull --model <model>`"
        return True, f"models ready: {', '.join(ready)}"


class H3ImageEngine:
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
        # The options as completed by the model's defaults, and the components they select by role.
        self.component_options, self.components = component_catalog(RUNTIME.models_root).select(model, component_options)
        spec = MODELS_BY_ID[model]
        self.provider = provider
        self.model = model
        self.workflow = str(spec["workflow"])
        self.pruned = bool(spec["pruned"])
        self.device = device
        self.memory_plan = memory_plan
        self.shared_gpu_memory = shared_gpu_memory
        self.attention_backend = attention_backend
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
            shared_gpu_memory=self.shared_gpu_memory, attention_backend=self.attention_backend,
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
        if not self.preloaded:
            raise InvalidArgumentError("engine is not preloaded", reason="engine_not_ready")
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
        selections = parse_lora_selections(loras) if loras is not None else self.loras
        unknown = sorted(
            {selection.id for selection in selections} - {selection.id for selection in self.loras}
        )
        if unknown:
            raise InvalidArgumentError(
                f"LoRAs {unknown} were not preloaded; restart with --lora to add them",
                reason="lora_not_preloaded",
            )
        if seed is not None and seed < 0:
            raise InvalidArgumentError("seed must be non-negative", reason="seed_invalid")
        return H3ImageGenerationRequest(
            prompt=prompt,
            output=Path(output),
            canvas=canvas,
            canvas_pixels=canvas_pixels,
            seed=seed,
            references=parsed_references,
            loras=selections,
        )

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
                    f"LoRA {selection.id!r} has role {record.role!r}; only composable LoRAs "
                    "can be selected with --lora",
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
                workflow=self.workflow, pruned=self.pruned,
            )


__all__ = ["H3ImageEngine", "MiniMaxH3ImageProvider"]

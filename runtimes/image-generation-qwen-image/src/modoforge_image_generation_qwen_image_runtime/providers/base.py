"""Provider and shared engine for the Qwen-Image 2.1 models."""

from __future__ import annotations

import importlib.util
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from modoforge_image_generation_qwen_image_runtime.errors import (
    InvalidArgumentError,
    MissingDependencyError,
)
from modoforge_image_generation_qwen_image_runtime.manifest import (
    MODELS_BY_ID,
    PROVIDER,
    TURBO_STEPS,
    component_catalog,
)
from modoforge_image_generation_qwen_image_runtime.providers.canvas import (
    resolve_canvas,
    validate_references,
)
from modoforge_image_generation_qwen_image_runtime.providers.components import (
    QwenImageComponentStore,
)
from modoforge_image_generation_qwen_image_runtime.providers.lora import (
    LoraSelection,
    check_model_compatibility,
    lora_catalog,
    parse_lora_selections,
)
from modoforge_image_generation_qwen_image_runtime.providers.request import (
    QwenImageGenerationRequest,
)
from modoforge_image_generation_qwen_image_runtime.runtime import RUNTIME

# Guidance scale applied when a negative prompt arrives without an explicit scale.
NEGATIVE_PROMPT_DEFAULT_CFG = 3.0


class QwenImage21Provider:
    """One provider over both models; a model's ``distilled`` flag fixes the sampler."""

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
        negative_prompt: str | None = None,
        height: int | None = None,
        width: int | None = None,
        aspect_ratio: str | None = None,
        resolution_tier: str | None = None,
        seed: int | None = None,
        num_inference_steps: int | None = None,
        true_cfg_scale: float | None = None,
        cfg_start: float | None = None,
        kv_cache: bool | None = None,
    ) -> dict[str, Any]:
        selections = parse_lora_selections(loras)
        engine = self.create_engine(
            model=model, component_options=component_options, device=device, memory_plan=memory_plan,
            shared_gpu_memory=shared_gpu_memory, attention_backend=attention_backend, loras=selections,
        )
        try:
            engine.preload()
            return engine.generate(
                prompt=prompt, output=output, references=references, negative_prompt=negative_prompt,
                height=height, width=width, aspect_ratio=aspect_ratio, resolution_tier=resolution_tier,
                seed=seed, num_inference_steps=num_inference_steps, true_cfg_scale=true_cfg_scale,
                cfg_start=cfg_start, kv_cache=kv_cache, loras=selections,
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
        store: QwenImageComponentStore | None = None,
    ) -> QwenImageEngine:
        if store is None:
            store = QwenImageComponentStore(models_root=RUNTIME.models_root, catalog=lora_catalog())
        return QwenImageEngine(
            provider=self, model=model, component_options=component_options, device=device,
            memory_plan=memory_plan, shared_gpu_memory=shared_gpu_memory, attention_backend=attention_backend,
            loras=loras, store=store,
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


class QwenImageEngine:
    """A model's selected components preloaded with composable LoRAs, shared by CLI and Server."""

    def __init__(
        self,
        *,
        provider: QwenImage21Provider,
        model: str,
        component_options: Mapping[str, Any],
        device: str,
        memory_plan: str,
        attention_backend: str,
        loras: tuple[LoraSelection, ...],
        store: QwenImageComponentStore,
        shared_gpu_memory: int = 0,
    ) -> None:
        # The options as completed by the model's defaults, and the components they select by role.
        self.component_options, self.components = component_catalog(RUNTIME.models_root).select(model, component_options)
        spec = MODELS_BY_ID[model]
        self.provider = provider
        self.model = model
        self.workflow = str(spec["workflow"])
        self.distilled = bool(spec["distilled"])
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
        negative_prompt: str | None = None,
        height: int | None = None,
        width: int | None = None,
        aspect_ratio: str | None = None,
        resolution_tier: str | None = None,
        seed: int | None = None,
        num_inference_steps: int | None = None,
        true_cfg_scale: float | None = None,
        cfg_start: float | None = None,
        kv_cache: bool | None = None,
        loras: tuple[Any, ...] | None = None,
    ) -> dict[str, Any]:
        if not self.preloaded:
            raise InvalidArgumentError("engine is not preloaded", reason="engine_not_ready")
        request = self.build_request(
            prompt=prompt, output=output, references=references, negative_prompt=negative_prompt,
            height=height, width=width, aspect_ratio=aspect_ratio, resolution_tier=resolution_tier,
            seed=seed, num_inference_steps=num_inference_steps, true_cfg_scale=true_cfg_scale,
            cfg_start=cfg_start, kv_cache=kv_cache, loras=loras,
        )
        result = self.store.run(request)
        return {
            "provider": self.provider.name,
            "model": self.model,
            **self.component_options,
            "components": self.components,
            "workflow": self.workflow,
            "output_path": str(request.output),
            "num_inference_steps": request.num_inference_steps,
            "true_cfg_scale": request.true_cfg_scale,
            "cfg_start": request.cfg_start,
            "references": [str(path) for path in request.references],
            "loras": [{"id": selection.id, "scale": selection.scale} for selection in request.loras],
            **(result or {}),
        }

    def validate_generation_options(
        self,
        *,
        references: tuple[str, ...] | None = None,
        negative_prompt: str | None = None,
        height: int | None = None,
        width: int | None = None,
        aspect_ratio: str | None = None,
        resolution_tier: str | None = None,
        seed: int | None = None,
        num_inference_steps: int | None = None,
        true_cfg_scale: float | None = None,
        cfg_start: float | None = None,
        kv_cache: bool | None = None,
        loras: tuple[Any, ...] | None = None,
    ) -> None:
        self.build_request(
            prompt="", output=Path("/dev/null"), references=references, negative_prompt=negative_prompt,
            height=height, width=width, aspect_ratio=aspect_ratio, resolution_tier=resolution_tier,
            seed=seed, num_inference_steps=num_inference_steps, true_cfg_scale=true_cfg_scale,
            cfg_start=cfg_start, kv_cache=kv_cache, loras=loras,
        )

    def build_request(
        self,
        *,
        prompt: str,
        output: Path,
        references: tuple[str, ...] | None,
        negative_prompt: str | None,
        height: int | None,
        width: int | None,
        aspect_ratio: str | None,
        resolution_tier: str | None,
        seed: int | None,
        num_inference_steps: int | None,
        true_cfg_scale: float | None,
        cfg_start: float | None,
        kv_cache: bool | None,
        loras: tuple[Any, ...] | None,
    ) -> QwenImageGenerationRequest:
        parsed_references = tuple(Path(str(reference)) for reference in (references or ()))
        validate_references(parsed_references)
        canvas, output_resolution = resolve_canvas(
            height=height, width=width, aspect_ratio=aspect_ratio, resolution_tier=resolution_tier,
            has_references=bool(parsed_references),
        )
        steps, cfg_scale, start = self._resolve_sampler(
            negative_prompt=negative_prompt, num_inference_steps=num_inference_steps,
            true_cfg_scale=true_cfg_scale, cfg_start=cfg_start,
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
        return QwenImageGenerationRequest(
            prompt=prompt,
            output=Path(output),
            workflow=self.workflow,
            canvas=canvas,
            output_resolution=output_resolution,
            seed=seed,
            references=parsed_references,
            negative_prompt=negative_prompt,
            true_cfg_scale=cfg_scale,
            cfg_start=start,
            num_inference_steps=steps,
            kv_cache=True if kv_cache is None else bool(kv_cache),
            loras=selections,
        )

    def _resolve_sampler(
        self,
        *,
        negative_prompt: str | None,
        num_inference_steps: int | None,
        true_cfg_scale: float | None,
        cfg_start: float | None,
    ) -> tuple[int | None, float, float]:
        """Return ``(steps, true_cfg_scale, cfg_start)`` under the model's sampling contract."""
        if self.distilled:
            if negative_prompt is not None or (true_cfg_scale is not None and true_cfg_scale != 1.0) or cfg_start:
                raise InvalidArgumentError(
                    f"model {self.model!r} is distilled and samples without guidance; "
                    "negative_prompt, true_cfg_scale and cfg_start need the base model",
                    reason="guidance_unsupported",
                )
            if num_inference_steps is not None and num_inference_steps != TURBO_STEPS:
                raise InvalidArgumentError(
                    f"model {self.model!r} fixes num_inference_steps={TURBO_STEPS} through its sigma grid",
                    reason="inference_steps_fixed",
                )
            return TURBO_STEPS, 1.0, 0.0
        if num_inference_steps is not None and num_inference_steps < 1:
            raise InvalidArgumentError("num_inference_steps must be positive", reason="inference_steps_invalid")
        scale = true_cfg_scale
        if scale is None:
            scale = NEGATIVE_PROMPT_DEFAULT_CFG if negative_prompt is not None else 1.0
        if scale < 1.0:
            raise InvalidArgumentError("true_cfg_scale must be at least 1", reason="guidance_invalid")
        if negative_prompt is not None and scale <= 1.0:
            raise InvalidArgumentError(
                "negative_prompt needs true_cfg_scale above 1", reason="guidance_invalid",
            )
        start = 0.0 if cfg_start is None else float(cfg_start)
        if not 0.0 <= start < 1.0:
            raise InvalidArgumentError("cfg_start must be in [0, 1)", reason="guidance_invalid")
        if start and scale <= 1.0:
            raise InvalidArgumentError("cfg_start needs true_cfg_scale above 1", reason="guidance_invalid")
        return num_inference_steps, float(scale), start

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
                workflow=self.workflow,
            )


__all__ = ["NEGATIVE_PROMPT_DEFAULT_CFG", "QwenImage21Provider", "QwenImageEngine"]

"""FLUX 3 Image Klein component store: the diffusers modular pipeline over a model's selected components.

The prompt upsampler step is removed from the blocks; when a prompt upsampler is among the
selected components, it is the first unit of the residency: it comes onto the
device for the caption, which replaces the prompt, and gives room back to the later phases.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from functools import partial
from typing import Any

from modoforge_runtime_common.memory_env import MemoryEnvironment

from modoforge_image_generation_flux_runtime.errors import (
    MissingDependencyError,
    ProviderExecutionError,
)
from modoforge_image_generation_flux_runtime.manifest import (
    COMPONENTS,
    FLUX3_TEXT_ENCODER_OUT_LAYERS,
    UNIT_DEMANDS,
    component_catalog,
    upsampler_activation,
)
from modoforge_image_generation_flux_runtime.providers.components_common import (
    FluxComponentStore,
    read_json,
)
from modoforge_image_generation_flux_runtime.providers.request import (
    FluxGenerationRequest,
)
from modoforge_image_generation_flux_runtime.providers.weights import load_upsampler

PIPELINE_COLLECTION = "flux-3-image-klein"
UPSAMPLER_STEP = "prompt_upsampler"
# Pixels the upsampler keeps of each reference image, by how many a request has (none, one, two, more).
UPSAMPLER_REFERENCE_PIXELS = (0, 1024 * 1024, 724 * 724, 512 * 512)


class Flux3KleinComponentStore(FluxComponentStore):
    """Loads a FLUX 3 model's components into a ``ModularPipeline`` and runs requests on it."""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.manager: Any = None
        self.upsampler: Any = None
        self.upsampler_processor: Any = None

    def load_components(
        self,
        *,
        model: str,
        components: Mapping[str, str],
        device: str,
        memory_plan: str,
        shared_gpu_memory: int = 0,
    ) -> None:
        torch = self._import("torch")
        diffusers = self._import("diffusers")
        transformers = self._import("transformers")
        self.begin(
            model=model, components=components, device=device, memory_plan=memory_plan,
            shared_gpu_memory=shared_gpu_memory,
        )
        catalog = component_catalog(self.models_root)
        index_directory = catalog.directory(components["pipeline_index"])
        dtype = torch.bfloat16

        if "prompt_upsampler" in components:
            self._add_prompt_upsampler(dtype=dtype)
        self.add_pipeline_units(dtype=dtype, vae_dtype=torch.float32)
        # The FLUX 3 text encoder component ships its tokenizer/processor files alongside the weights.
        tokenizer = transformers.AutoProcessor.from_pretrained(catalog.directory(components["text_encoder"]))

        # The repository names its blocks class in the pipeline index; it ships no separate blocks config.
        index = read_json(index_directory / "modular_model_index.json")
        blocks = getattr(diffusers, str(index["_blocks_class_name"]))()
        blocks.sub_blocks.pop(UPSAMPLER_STEP, None)
        self.manager = diffusers.ComponentsManager()
        self.pipeline = blocks.init_pipeline(
            index_directory, components_manager=self.manager, collection=PIPELINE_COLLECTION,
        )
        self.pipeline.update_components(
            transformer=self.transformer, text_encoder=self.text_encoder, tokenizer=tokenizer, vae=self.vae,
        )

    def _add_prompt_upsampler(self, *, dtype: Any) -> None:
        transformers = self._import("transformers")
        component_id = self.components["prompt_upsampler"]
        catalog = component_catalog(self.models_root)
        directory = catalog.directory(component_id)
        self.upsampler_processor = transformers.AutoProcessor.from_pretrained(directory)
        self.upsampler = load_upsampler(catalog.weight_files(component_id), directory, device=self.device, dtype=dtype)
        self.residency.add(
            "prompt_upsampler", self.upsampler, demand=UNIT_DEMANDS["prompt_upsampler"],
            activation_bytes=upsampler_activation(component_id, 0), declaration=COMPONENTS[component_id],
        )

    def size_request(self, pixels: int, reference_pixels: Sequence[int], environment: MemoryEnvironment) -> dict[str, int]:
        estimates = super().size_request(pixels, reference_pixels, environment)
        if "prompt_upsampler" in self.components:
            budget = UPSAMPLER_REFERENCE_PIXELS[min(len(reference_pixels), len(UPSAMPLER_REFERENCE_PIXELS) - 1)]
            seen = sum(min(size, budget) for size in reference_pixels)
            estimates["prompt_upsampler"] = upsampler_activation(self.components["prompt_upsampler"], seen)
        return estimates

    def run(self, request: FluxGenerationRequest) -> dict[str, Any]:
        images = [self.load_image(path) for path in request.references]
        kwargs: dict[str, Any] = {
            "num_inference_steps": request.num_inference_steps,
            "text_encoder_out_layers": FLUX3_TEXT_ENCODER_OUT_LAYERS,
            "output": "images",
        }
        if request.canvas is not None:
            kwargs["height"], kwargs["width"] = request.canvas
        if images:
            kwargs["image"] = images
        if not self.distilled:
            self._configure_guidance(request.guidance_scale)
            if request.negative_prompt is not None:
                kwargs["negative_prompt"] = request.negative_prompt
        generator, seed = self.make_generator(request.seed)
        kwargs["generator"] = generator
        self.reweight_loras(request.loras)
        # An edit without an explicit canvas keeps the first reference image's size.
        height, width = request.canvas or (images[0].height, images[0].width)
        reference_pixels = [image.width * image.height for image in images]

        def attempt() -> tuple[str | None, Any]:
            # A request run again after it ran out of device memory starts from the same noise.
            generator.manual_seed(seed)
            caption = None
            if "prompt_upsampler" in self.components:
                caption = self.upsample_prompt(request.prompt, images, list(request.boxes))
            try:
                result = self.pipeline(prompt=request.prompt if caption is None else caption, **kwargs)
            except Exception as exc:
                raise ProviderExecutionError(f"FLUX 3 generation failed: {exc}", reason="generation_failed") from exc
            return caption, result

        caption, result = self.residency.run(partial(self.size_request, height * width, reference_pixels), attempt)
        image = result[0]
        self.save_image(image, request.output)
        return {
            "seed": seed, "width": image.width, "height": image.height, "caption": caption,
            "warnings": self.request_warnings(),
        }

    def _configure_guidance(self, guidance_scale: float | None) -> None:
        diffusers = self._import("diffusers")
        scale = 1.0 if guidance_scale is None else float(guidance_scale)
        self.pipeline.update_components(guider=diffusers.ClassifierFreeGuidance(guidance_scale=scale))

    def upsample_prompt(self, prompt: str, images: list[Any], boxes: list[dict[str, Any]]) -> str:
        """Expand the request with the selected prompt upsampler.

        diffusers' ``upsample_prompt`` picks the system prompt by mode (t2i / i2i, with or
        without boxes), locks the user's boxes into the caption's box table and validates
        anything the upsampler adds.
        """
        torch = self._import("torch")
        try:
            from diffusers.modular_pipelines.flux3.prompt_upsampler import (
                prepare_references,
                upsample_prompt,
            )
        except ImportError as exc:
            raise MissingDependencyError(
                "diffusers with FLUX 3 modular pipelines is required for prompt upsampling",
                reason="diffusers_missing",
            ) from exc
        # ``generate`` encodes the reference images before the model's first forward, so no hook has run yet.
        self.residency.activate("prompt_upsampler")
        try:
            with torch.no_grad():
                return upsample_prompt(
                    self.upsampler, self.upsampler_processor, request=prompt,
                    images=prepare_references(images) if images else None,
                    boxes=boxes or None,
                )
        except Exception as exc:
            raise ProviderExecutionError(f"prompt upsampling failed: {exc}", reason="prompt_upsample_failed") from exc

    def close(self) -> None:
        self.manager = None
        self.upsampler = None
        self.upsampler_processor = None
        super().close()


__all__ = ["PIPELINE_COLLECTION", "Flux3KleinComponentStore"]

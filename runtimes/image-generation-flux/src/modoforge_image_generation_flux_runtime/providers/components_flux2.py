"""FLUX.2 [klein] component store: ``Flux2KleinPipeline`` assembled from a model's selected components."""

from __future__ import annotations

from collections.abc import Mapping
from functools import partial
from typing import Any

from modoforge_image_generation_flux_runtime.errors import ProviderExecutionError
from modoforge_image_generation_flux_runtime.manifest import (
    FLUX2_TEXT_ENCODER_OUT_LAYERS,
    component_catalog,
)
from modoforge_image_generation_flux_runtime.providers.components_common import (
    FluxComponentStore,
    read_json,
)
from modoforge_image_generation_flux_runtime.providers.request import (
    FluxGenerationRequest,
)


class Flux2KleinComponentStore(FluxComponentStore):
    """Loads a FLUX.2 [klein] model's components into a ``Flux2KleinPipeline`` and runs requests on it."""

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
        dtype = torch.bfloat16

        self.add_pipeline_units(dtype=dtype, vae_dtype=dtype)
        tokenizer = transformers.AutoTokenizer.from_pretrained(catalog.directory(components["tokenizer"]))
        scheduler = diffusers.FlowMatchEulerDiscreteScheduler.from_pretrained(catalog.directory(components["scheduler"]))
        index = read_json(catalog.directory(components["pipeline_index"]) / "model_index.json")
        self.pipeline = diffusers.Flux2KleinPipeline(
            scheduler=scheduler, vae=self.vae, text_encoder=self.text_encoder, tokenizer=tokenizer,
            transformer=self.transformer, is_distilled=bool(index.get("is_distilled", self.distilled)),
        )

    def run(self, request: FluxGenerationRequest) -> dict[str, Any]:
        images = [self.load_image(path) for path in request.references]
        kwargs: dict[str, Any] = {
            "prompt": request.prompt,
            "num_inference_steps": request.num_inference_steps,
            # ignored by the pipeline for distilled models; the engine already validated it
            "guidance_scale": request.guidance_scale if request.guidance_scale is not None else 1.0,
            "text_encoder_out_layers": FLUX2_TEXT_ENCODER_OUT_LAYERS,
        }
        if request.canvas is not None:
            kwargs["height"], kwargs["width"] = request.canvas
        if images:
            kwargs["image"] = images
        generator, seed = self.make_generator(request.seed)
        kwargs["generator"] = generator
        self.reweight_loras(request.loras)
        # An edit without an explicit canvas keeps the first reference image's size.
        height, width = request.canvas or (images[0].height, images[0].width)
        reference_pixels = [image.width * image.height for image in images]

        def attempt() -> Any:
            # A request run again after it ran out of device memory starts from the same noise.
            generator.manual_seed(seed)
            try:
                return self.pipeline(**kwargs)
            except Exception as exc:
                raise ProviderExecutionError(f"FLUX.2 generation failed: {exc}", reason="generation_failed") from exc

        result = self.residency.run(partial(self.size_request, height * width, reference_pixels), attempt)
        image = result.images[0]
        self.save_image(image, request.output)
        return {
            "seed": seed, "width": image.width, "height": image.height, "caption": None,
            "warnings": self.request_warnings(),
        }


__all__ = ["Flux2KleinComponentStore"]

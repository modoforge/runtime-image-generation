"""Check the manifest's component memory declarations against the downloaded weights.

Run with the runtime's Python:

    python scripts/validate_memory_manifest.py                  every downloaded component, file headers only
    python scripts/validate_memory_manifest.py --print          also print what the files amount to
    python scripts/validate_memory_manifest.py --activations    run a default request and compare each phase
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path
from typing import Any

import diffusers
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from modoforge_image_generation_flux_runtime.manifest import (  # noqa: E402
    COMPONENTS,
    DEFAULT_MODEL,
    MODELS_BY_ID,
    PROVIDER,
    component_catalog,
)
from modoforge_image_generation_flux_runtime.providers import get_flux_provider  # noqa: E402
from modoforge_image_generation_flux_runtime.providers.weights import (  # noqa: E402
    load_text_encoder,
    load_transformer,
    load_upsampler,
)
from modoforge_image_generation_flux_runtime.runtime import RUNTIME  # noqa: E402
from modoforge_runtime_common.block_stream import stream_diffusers_model  # noqa: E402
from modoforge_runtime_common.memory_audit import PhasePeaks, audit  # noqa: E402

PROMPT = "A red fox beside a weathered wooden signpost in a snowy pine forest at golden hour"
DECLARATIONS = {name: spec for name, spec in COMPONENTS.items() if "memory" in spec}
# The FLUX 3 VAE decodes in float32, the FLUX.2 ones in bfloat16.
FLOAT32_VAES = ("vae-flux3",)


def bind(component_id: str) -> Any | None:
    catalog = component_catalog(RUNTIME.models_root)
    if not catalog.ready(component_id):
        return None
    paths, directory = catalog.weight_files(component_id), catalog.directory(component_id)
    spec = COMPONENTS[component_id]
    if spec["kind"] == "vae":
        dtype = torch.float32 if component_id in FLOAT32_VAES else torch.bfloat16
        return stream_diffusers_model(diffusers.AutoencoderKLFlux2, directory, paths, compute_dtype=dtype, device="cpu")
    if spec["kind"] == "text_encoder":
        return load_text_encoder(
            paths, directory, model_type=spec["model_type"], keep_layers=spec["keep_layers"],
            device="cpu", dtype=torch.bfloat16,
        )
    if spec["kind"] == "prompt_upsampler":
        return load_upsampler(paths, directory, device="cpu", dtype=torch.bfloat16)
    return load_transformer(paths, directory, family=spec["family"], device="cpu", dtype=torch.bfloat16)


def measure(model: str, device: str) -> PhasePeaks:
    engine = get_flux_provider(PROVIDER).create_engine(
        model=model, component_options={}, device=device, memory_plan="auto",
    )
    try:
        engine.preload()
        peaks = PhasePeaks(engine.store.residency)
        with tempfile.TemporaryDirectory() as directory:
            engine.generate(prompt=PROMPT, output=Path(directory) / "image.png", seed=0)
        peaks.close()
        return peaks
    finally:
        engine.close()


if __name__ == "__main__":
    raise SystemExit(audit(
        None, declarations=DECLARATIONS, models=MODELS_BY_ID, default_model=DEFAULT_MODEL, bind=bind, measure=measure,
    ))

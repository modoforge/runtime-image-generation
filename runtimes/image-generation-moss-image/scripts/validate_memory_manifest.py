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

from modoforge_image_generation_moss_image_runtime.manifest import (  # noqa: E402
    COMPONENTS,
    DEFAULT_MODEL,
    MODELS_BY_ID,
    PROVIDER,
    component_catalog,
)
from modoforge_image_generation_moss_image_runtime.providers import (  # noqa: E402
    get_moss_image_provider,
    moss_pipeline,
)
from modoforge_image_generation_moss_image_runtime.providers.weights import (  # noqa: E402
    load_text_model,
    load_transformer,
)
from modoforge_image_generation_moss_image_runtime.runtime import RUNTIME  # noqa: E402
from modoforge_runtime_common.block_stream import stream_diffusers_model  # noqa: E402
from modoforge_runtime_common.memory_audit import PhasePeaks, audit  # noqa: E402

PROMPT = "A red fox beside a weathered wooden signpost in a snowy pine forest at golden hour"
# Label -> the mapping holding its declaration; a role is labelled ``component:role``.
DECLARATIONS = {name: spec for name, spec in COMPONENTS.items() if "memory" in spec} | {
    f"{name}:{role}": entry for name, spec in COMPONENTS.items() for role, entry in spec.get("roles", {}).items()
}


def bind(label: str) -> Any | None:
    component_id, _, role = label.partition(":")
    catalog = component_catalog(RUNTIME.models_root)
    if not catalog.ready(component_id):
        return None
    paths, directory = catalog.weight_files(component_id), catalog.directory(component_id)
    kind = COMPONENTS[component_id]["kind"]
    if kind == "vae":
        return stream_diffusers_model(
            diffusers.AutoencoderKLFlux2, directory, paths, compute_dtype=torch.float32, device="cpu",
        )
    if kind == "text_encoder":
        return load_text_model(paths, directory, with_head=role == "generator", device="cpu", dtype=torch.bfloat16)
    return load_transformer(
        paths, directory, transformer_class=moss_pipeline.MOSSImageTransformer, device="cpu", dtype=torch.bfloat16,
    )


def measure(model: str, device: str) -> PhasePeaks:
    engine = get_moss_image_provider(PROVIDER).create_engine(
        model=model, component_options={}, device=device, memory_plan="auto", prompt_enhancer="off",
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

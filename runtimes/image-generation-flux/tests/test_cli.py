from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import modoforge_image_generation_flux_runtime.cli as cli
import modoforge_image_generation_flux_runtime.manifest as manifest
import pytest
from modoforge_image_generation_flux_runtime.runtime import RUNTIME
from modoforge_runtime_common.errors import InvalidArgumentError, ProviderExecutionError
from modoforge_runtime_common.memory_plan import declaration_problems, plan_requirements
from modoforge_runtime_common.runtime_cli import RuntimeCLI

PACKAGE = Path(__file__).resolve().parents[1] / "src" / "modoforge_image_generation_flux_runtime"
# Declarations and selection do not depend on the models root.
CATALOG = manifest.component_catalog(Path("/models"))


def _materialize_component(root: Path, component_id: str) -> None:
    catalog = manifest.component_catalog(root)
    directory = catalog.directory(component_id)
    directory.mkdir(parents=True, exist_ok=True)
    for name in catalog.files(component_id):
        (directory / name).write_bytes(b"x")


def _downloaded(root: Path) -> set[str]:
    catalog = manifest.component_catalog(root)
    return {name for name in manifest.COMPONENTS if catalog.ready(name)}


@pytest.fixture
def requested(monkeypatch) -> list[tuple[str, str, str]]:
    """Replace the Hugging Face download with one that records what was asked for."""
    import huggingface_hub

    calls: list[tuple[str, str, str]] = []

    def fake_download(*, repo_id: str, filename: str, revision: str, local_dir: Path) -> str:
        calls.append((repo_id, filename, revision))
        path = Path(local_dir) / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"x")
        return str(path)

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", fake_download)
    return calls


@pytest.fixture
def models_root(tmp_path: Path) -> Path:
    """Point the frozen RUNTIME at a temporary models root for one test."""
    root = tmp_path / "image_generation_flux"
    original = RUNTIME.models_root
    object.__setattr__(RUNTIME, "models_root", root)
    try:
        yield root
    finally:
        object.__setattr__(RUNTIME, "models_root", original)


def test_server_command_import_does_not_load_web_stack() -> None:
    result = subprocess.run(
        [
            sys.executable, "-c",
            "import sys; import modoforge_image_generation_flux_runtime.commands.server; "
            "assert 'fastapi' not in sys.modules; assert 'uvicorn' not in sys.modules; "
            "assert 'torch' not in sys.modules; assert 'diffusers' not in sys.modules",
        ],
        check=False, capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stderr


def test_runtime_and_cli_use_canonical_architecture() -> None:
    assert RUNTIME.name == "image-generation-flux"
    assert RUNTIME.models_root.name == "image_generation_flux"
    assert RUNTIME.provider_identities() == (("image-generation", "flux"),)
    assert isinstance(cli.build_cli(), RuntimeCLI)
    for name in ("runtime.py", "param.py", "manifest.py", "cli.py", "device.py"):
        assert (PACKAGE / name).is_file()
    assert not (PACKAGE / "errors.py").exists()
    for name in (
        "provider.py", "components_common.py", "components_flux2.py", "components_flux3.py", "lora.py",
        "canvas.py", "boxes.py", "weights.py", "request.py",
    ):
        assert (PACKAGE / "providers" / name).is_file()
    # Component downloads and the ``models`` download commands live in runtime-common.
    for name in ("bundle_build.py", "weights_io.py", "downloads.py"):
        assert not (PACKAGE / "providers" / name).exists()
    for name in ("models_build_bundle.py", "models_pull.py", "models_prefetch.py"):
        assert not (PACKAGE / "commands" / name).exists()
    assert not (PACKAGE.parents[1] / "scripts" / "derived-bundles.sh").exists()
    parser = cli.build_cli().parser
    server_args = parser.parse_args([
        "server", "run", "--state-file", "/tmp/state.json", "--parent-pid", "0", "--transport", "tcp",
        "--model", "flux3-klein", "--prompt-enhancer", "abliterated",
    ])
    assert (server_args.command, server_args.server_command) == ("server", "run")
    assert server_args.provider == "flux" and server_args.model == "flux3-klein"
    assert (server_args.prompt_enhancer, server_args.prompt_enhancer_precision) == ("abliterated", None)
    default_args = parser.parse_args(["generate", "--prompt", "p", "--output", "/tmp/o.png"])
    assert default_args.model == manifest.DEFAULT_MODEL
    # Component options stay unset on the command line; the model's tables complete them.
    assert {getattr(default_args, key) for key in manifest.COMPONENT_OPTION_KEYS} == {None}
    generate_args = parser.parse_args([
        "generate", "--prompt", "p", "--output", "/tmp/o.png", "--lora", "style:0.8",
        "--reference", "/tmp/a.png", "--aspect-ratio", "16:9", "--vae-decoder", "small",
        "--model", "flux3-klein-base", "--model-precision", "nvfp4", "--text-encoder", "abliterated",
        "--text-encoder-precision", "bf16", "--prompt-enhancer", "official", "--prompt-enhancer-precision", "w4a8",
        "--box", '{"id": "a", "desc": "d", "bbox": [0, 0, 1, 1]}',
    ])
    assert generate_args.lora == ["style:0.8"] and generate_args.reference == ["/tmp/a.png"]
    assert generate_args.aspect_ratio == "16:9"
    assert [getattr(generate_args, key) for key in manifest.COMPONENT_OPTION_KEYS] == [
        "nvfp4", "abliterated", "bf16", "small", "official", "w4a8",
    ]
    assert generate_args.box == ['{"id": "a", "desc": "d", "bbox": [0, 0, 1, 1]}']
    assert generate_args.num_inference_steps is None and generate_args.guidance_scale is None
    with pytest.raises(SystemExit):
        parser.parse_args(["generate", "--output", "/tmp/o.png"])
    with pytest.raises(SystemExit):
        parser.parse_args(["generate", "--prompt", "p", "--output", "/tmp/o.png", "--resolution-tier", "3K"])
    with pytest.raises(SystemExit):
        parser.parse_args(["generate", "--prompt", "p", "--output", "/tmp/o.png", "--model", "flux3-klein-int8"])
    with pytest.raises(SystemExit):
        parser.parse_args(["generate", "--prompt", "p", "--output", "/tmp/o.png", "--prompt-enhancer", "int8"])


def test_manifest_models_and_component_options_are_consistent() -> None:
    assert manifest.SUPPORTED_MODEL_IDS == (
        "flux2-klein-4b", "flux2-klein-9b", "flux2-klein-base-4b", "flux2-klein-base-9b", "flux3-klein", "flux3-klein-base",
    )
    assert manifest.DEFAULT_MODEL == "flux2-klein-4b"
    assert manifest.DEFAULT_MODELS_BY_FAMILY == {"flux2": "flux2-klein-4b", "flux3": "flux3-klein"}
    assert manifest.COMPONENT_OPTION_KEYS == (
        "model_precision", "text_encoder", "text_encoder_precision", "vae_decoder", "prompt_enhancer",
        "prompt_enhancer_precision",
    )
    selectable: set[str] = set()
    for spec in manifest.SUPPORTED_MODELS:
        family = spec["family"]
        assert spec["status"] == "implemented" and spec["download_gb"] > 0
        assert spec["distilled"] == ("-base" not in spec["id"])
        slots = spec["component_options"]
        assert tuple(slots) == ("transformer", "text_encoder", "vae", "prompt_enhancer")
        # Every row carries the values its components declare about themselves.
        for precision, (transformer,) in slots["transformer"]["choices"]:
            facts = manifest.COMPONENTS[transformer]
            assert transformer == f"transformer-{spec['id']}-{precision}"
            assert (facts["kind"], facts["family"], facts["precision"]) == ("transformer", family, precision)
        for variant, precision, (text_encoder,) in slots["text_encoder"]["choices"]:
            facts = manifest.COMPONENTS[text_encoder]
            assert (facts["kind"], facts["variant"], facts["precision"]) == ("text_encoder", variant, precision)
            if variant == "abliterated":
                assert precision == "bf16" and facts["format"] == manifest.FORMAT_SAFETENSORS
        for _decoder, (vae,) in slots["vae"]["choices"]:
            assert manifest.COMPONENTS[vae]["kind"] == "vae"
        for variant, precision, (upsampler,) in slots["prompt_enhancer"]["choices"][1:]:
            facts = manifest.COMPONENTS[upsampler]
            assert (facts["kind"], facts["variant"], facts["precision"]) == ("prompt_upsampler", variant, precision)
        # The default options are the official bf16 weights, the model's own VAE and no prompt upsampler.
        assert CATALOG.select(spec["id"], {})[0] == {
            "model_precision": "bf16", "text_encoder": "official", "text_encoder_precision": "bf16",
            "vae_decoder": "full", "prompt_enhancer": "off", "prompt_enhancer_precision": None,
        }
        negative = manifest.CAPABILITY_NEGATIVE_PROMPT in spec["capabilities"]
        keep_layers = {manifest.COMPONENTS[row[-1][0]]["keep_layers"] for row in slots["text_encoder"]["choices"]}
        if family == manifest.FAMILY_FLUX2:
            assert spec["id"].startswith("flux2-") and spec["default_guidance_scale"] in (None, 4.0)
            assert spec["components"][:2] == ("tokenizer-flux2", "scheduler-flux2")
            assert spec["commercial_use"] == spec["id"].endswith("-4b")
            assert [row[0] for row in slots["transformer"]["choices"]] == ["bf16"]
            assert [row[0] for row in slots["vae"]["choices"]] == ["full", "small"]
            assert slots["prompt_enhancer"]["choices"] == (("off", None, ()),)
            assert keep_layers == {manifest.FLUX2_TEXT_ENCODER_KEEP_LAYERS}
            assert not negative and "layout_boxes" not in spec["capabilities"]
        else:
            assert spec["id"].startswith("flux3-") and spec["default_guidance_scale"] in (None, 3.5)
            assert len(spec["components"]) == 1 and not spec["commercial_use"]
            assert [row[0] for row in slots["transformer"]["choices"]] == ["bf16", "int8", "nvfp4"]
            assert [row[0] for row in slots["vae"]["choices"]] == ["full"]
            assert [row[:2] for row in slots["prompt_enhancer"]["choices"]] == [
                ("off", None), ("official", "int8"), ("official", "w4a8"), ("official", "bf16"), ("abliterated", "bf16"),
            ]
            assert keep_layers == {manifest.FLUX3_TEXT_ENCODER_KEEP_LAYERS}
            assert "layout_boxes" in spec["capabilities"] and negative == (not spec["distilled"])
        assert manifest.COMPONENTS[spec["components"][-1]]["kind"] == "pipeline_index"
        selectable.update(name for slot in slots.values() for row in slot["choices"] for name in row[-1])
    # Every weight file is reachable through an option, everything else through a model's fixed components.
    fixed = {name for spec in manifest.SUPPORTED_MODELS for name in spec["components"]}
    assert selectable | fixed == set(manifest.COMPONENTS) and not selectable & fixed
    assert {manifest.COMPONENTS[name]["kind"] for name in selectable} == {
        "transformer", "text_encoder", "vae", "prompt_upsampler",
    }
    assert [item["id"] for item in manifest.SUPPORTED_COMPONENTS] == list(manifest.COMPONENTS)
    # The fp8 encoder exists for Qwen3-8B only.
    assert [row[1] for row in manifest.TEXT_ENCODER_CHOICES["flux2-klein-4b"]] == ["bf16", "fp4", "bf16"]
    assert [row[1] for row in manifest.TEXT_ENCODER_CHOICES["flux2-klein-9b"]] == ["bf16", "fp8", "fp4", "bf16"]
    assert manifest.COMPONENTS["text_encoder-qwen3-8b-fp8"]["quantization"] == "fp8_mixed"
    for component_id, spec in manifest.COMPONENTS.items():
        assert spec["sources"] and all(item["revision"] and item["files"] for item in spec["sources"])
        files = CATALOG.files(component_id)
        assert len(files) == len(set(files)), component_id
        # A component is gated when any repository it downloads from is.
        assert spec.get("gated", False) == any(item["repo"] in manifest.GATED_REPOS for item in spec["sources"])
        weights = CATALOG.weight_files(component_id)
        if spec["format"] == manifest.FORMAT_DIFFUSERS:
            assert weights == ()
            continue
        assert weights, component_id
        assert (spec["format"] == manifest.FORMAT_COMFY) == ("quantization" in spec), component_id
        if spec["kind"] == "text_encoder":
            assert "config.json" in files and spec["model_type"] in ("qwen3", "qwen3_vl")
        if spec["format"] == manifest.FORMAT_COMFY:
            assert spec["sources"][0]["repo"] in (manifest.COMFY_K4_REPO, manifest.COMFY_K9_REPO, manifest.F3_COMFY_REPO)
            assert weights == (CATALOG.directory(component_id) / files[0],)
    # Official bf16 components list their shards in order for the same loader.
    shards = CATALOG.weight_files("text_encoder-qwen3-8b-bf16")
    assert len(shards) == 4 and [path.name for path in shards] == sorted(path.name for path in shards)
    # Only the abliterated encoder gates the Apache-2.0 4B models.
    assert manifest.COMPONENTS["text_encoder-qwen3-4b-abliterated-bf16"]["gated"] is True
    assert not any(manifest.COMPONENTS[name].get("gated") for name in CATALOG.select("flux2-klein-4b", {})[1].values())
    assert manifest.F3_COMFY_REPO in manifest.GATED_REPOS
    assert manifest.FLUX2_TEXT_ENCODER_KEEP_LAYERS == max(manifest.FLUX2_TEXT_ENCODER_OUT_LAYERS) + 1
    assert manifest.FLUX3_TEXT_ENCODER_KEEP_LAYERS == max(manifest.FLUX3_TEXT_ENCODER_OUT_LAYERS) + 1


@pytest.mark.parametrize(("model", "options", "transformer", "text_encoder"), [
    ("flux2-klein-4b", {}, "transformer-flux2-klein-4b-bf16", "text_encoder-qwen3-4b-bf16"),
    ("flux2-klein-4b", {"text_encoder_precision": "fp4"}, "transformer-flux2-klein-4b-bf16", "text_encoder-qwen3-4b-fp4"),
    ("flux2-klein-base-4b", {"text_encoder": "abliterated"}, "transformer-flux2-klein-base-4b-bf16", "text_encoder-qwen3-4b-abliterated-bf16"),
    ("flux2-klein-9b", {}, "transformer-flux2-klein-9b-bf16", "text_encoder-qwen3-8b-bf16"),
    ("flux2-klein-9b", {"text_encoder_precision": "fp8"}, "transformer-flux2-klein-9b-bf16", "text_encoder-qwen3-8b-fp8"),
    ("flux2-klein-base-9b", {"text_encoder_precision": "fp4"}, "transformer-flux2-klein-base-9b-bf16", "text_encoder-qwen3-8b-fp4"),
    ("flux2-klein-base-9b", {"text_encoder": "abliterated"}, "transformer-flux2-klein-base-9b-bf16", "text_encoder-qwen3-8b-abliterated-bf16"),
    ("flux3-klein", {}, "transformer-flux3-klein-bf16", "text_encoder-qwen3vl-4b-bf16"),
    ("flux3-klein", {"model_precision": "int8", "text_encoder_precision": "int8"}, "transformer-flux3-klein-int8", "text_encoder-qwen3vl-4b-int8"),
    ("flux3-klein", {"model_precision": "nvfp4", "text_encoder_precision": "int8"}, "transformer-flux3-klein-nvfp4", "text_encoder-qwen3vl-4b-int8"),
    # The slots are independent: a transformer precision alone leaves the encoder at its default.
    ("flux3-klein", {"model_precision": "int8"}, "transformer-flux3-klein-int8", "text_encoder-qwen3vl-4b-bf16"),
    ("flux3-klein-base", {"text_encoder": "abliterated"}, "transformer-flux3-klein-base-bf16", "text_encoder-qwen3vl-4b-abliterated-bf16"),
    ("flux3-klein-base", {"model_precision": "int8", "text_encoder": "abliterated"}, "transformer-flux3-klein-base-int8", "text_encoder-qwen3vl-4b-abliterated-bf16"),
    ("flux3-klein-base", {"model_precision": "nvfp4", "text_encoder": "abliterated"}, "transformer-flux3-klein-base-nvfp4", "text_encoder-qwen3vl-4b-abliterated-bf16"),
])
def test_component_options_select_the_components_by_role(model: str, options: dict, transformer: str, text_encoder: str) -> None:
    completed, components = CATALOG.select(model, options)
    spec = manifest.MODELS_BY_ID[model]
    fixed = {manifest.COMPONENTS[name]["kind"]: name for name in spec["components"]}
    assert components == {
        "transformer": transformer, "text_encoder": text_encoder, "vae": f"vae-{spec['family']}", **fixed,
    }
    assert set(fixed) == ({"tokenizer", "scheduler", "pipeline_index"} if spec["family"] == "flux2" else {"pipeline_index"})
    assert tuple(completed) == manifest.COMPONENT_OPTION_KEYS
    assert (completed["vae_decoder"], completed["prompt_enhancer"], completed["prompt_enhancer_precision"]) == (
        "full", "off", None,
    )
    assert completed["model_precision"] == manifest.COMPONENTS[transformer]["precision"]
    assert (completed["text_encoder"], completed["text_encoder_precision"]) == (
        manifest.COMPONENTS[text_encoder]["variant"], manifest.COMPONENTS[text_encoder]["precision"],
    )


def test_vae_decoder_and_prompt_enhancer_select_their_components() -> None:
    assert CATALOG.select("flux2-klein-9b", {"vae_decoder": "small"})[1]["vae"] == "vae-flux2-small-decoder"
    completed, components = CATALOG.select("flux3-klein", {"prompt_enhancer": "official"})
    assert completed["prompt_enhancer_precision"] == "int8"
    assert list(components) == ["transformer", "text_encoder", "vae", "prompt_upsampler", "pipeline_index"]
    assert components["prompt_upsampler"] == "prompt_upsampler-flux3-pup-int8"
    for precision in ("w4a8", "bf16"):
        _completed, components = CATALOG.select(
            "flux3-klein-base", {"prompt_enhancer": "official", "prompt_enhancer_precision": precision},
        )
        assert components["prompt_upsampler"] == f"prompt_upsampler-flux3-pup-{precision}"
    completed, components = CATALOG.select("flux3-klein", {"prompt_enhancer": "abliterated"})
    assert completed["prompt_enhancer_precision"] == "bf16"
    assert components["prompt_upsampler"] == "prompt_upsampler-flux3-pup-abliterated-bf16"


@pytest.mark.parametrize(("model", "options", "message"), [
    ("flux2-klein-4b", {"prompt_enhancer": "official"}, r"no prompt_enhancer='official'; available: \['off'\]"),
    ("flux3-klein", {"vae_decoder": "small"}, r"no vae_decoder='small'; available: \['full'\]"),
    ("flux2-klein-base-9b", {"model_precision": "int8"}, r"no model_precision='int8'; available: \['bf16'\]"),
    ("flux2-klein-4b", {"text_encoder_precision": "fp8"}, r"no text_encoder_precision='fp8' with text_encoder='official'; available: \['bf16', 'fp4'\]"),
    ("flux3-klein", {"text_encoder": "abliterated", "text_encoder_precision": "int8"}, r"with text_encoder='abliterated'; available: \['bf16'\]"),
    ("flux3-klein", {"prompt_enhancer": "abliterated", "prompt_enhancer_precision": "int8"}, r"with prompt_enhancer='abliterated'; available: \['bf16'\]"),
    ("flux3-klein", {"prompt_enhancer_precision": "int8"}, r"no prompt_enhancer_precision='int8' with prompt_enhancer='off'"),
])
def test_a_model_rejects_the_options_it_does_not_offer(model: str, options: dict, message: str) -> None:
    with pytest.raises(InvalidArgumentError, match=message) as error:
        CATALOG.select(model, options)
    assert error.value.reason == "unsupported_component_option"


def test_components_declare_their_memory_and_models_derive_what_each_plan_needs() -> None:
    for component_id, spec in manifest.COMPONENTS.items():
        if spec["kind"] in manifest.UNIT_DEMANDS:
            assert declaration_problems(spec) == [], component_id
        else:
            assert "memory" not in spec and "memory_plans" not in spec
        # Block stacks may stream; VAEs and prompt upsamplers only run whole.
        if spec["kind"] in ("vae", "prompt_upsampler"):
            assert spec["memory_plans"] == ("resident", "staged") and "mib" in spec["memory"]
        if spec["kind"] == "text_encoder":
            # The declared stack is the truncated encoder the loader builds.
            assert spec["memory"]["blocks"] == spec["keep_layers"]
    # Both families share one activation model with their own coefficients.
    assert manifest.COMPONENTS["transformer-flux2-klein-4b-bf16"]["memory"]["activation_per_pixel"] == 1700
    assert manifest.COMPONENTS["transformer-flux3-klein-int8"]["memory"]["activation_per_pixel"] == 1400
    assert manifest.COMPONENTS["vae-flux2"]["memory"]["activation_per_pixel"] == 4400
    assert manifest.COMPONENTS["vae-flux3"]["memory"]["activation_per_pixel"] == 7400
    for spec in manifest.SUPPORTED_MODELS:
        assert tuple(spec["memory"]) == spec["memory_plans"] == ("resident", "staged", "streamed")
        needs = [spec["memory"][level]["vram_mib"] for level in spec["memory_plans"]]
        assert needs == sorted(needs, reverse=True)
    megapixel = 1024 * 1024
    default = manifest.MODELS_BY_ID[manifest.DEFAULT_MODEL]
    # Resident: every component beside the largest activation, the VAE decoding a megapixel whole.
    assert default["memory"]["resident"]["vram_mib"] == (742 + 5391) + (372 + 7021) + 161 + 4400 + 768
    # Staged: the 4B DiT whole (trunk + 25 blocks) with a megapixel of activations, plus the device margin.
    assert default["memory"]["staged"] == {"vram_mib": 372 + 7021 + 1700 + 768, "ram_mib": 4096}
    # Streamed: the DiT on its trunk with two blocks in flight; its blocks wait in host RAM.
    assert default["memory"]["streamed"] == {"vram_mib": 372 + 2 * 469 + 1700 + 768, "ram_mib": 7021 + 4096}
    # A prompt upsampler only runs whole, so its precision sets the floor of every plan.
    _options, components = CATALOG.select("flux3-klein", {
        "model_precision": "int8", "text_encoder_precision": "int8",
        "prompt_enhancer": "official", "prompt_enhancer_precision": "w4a8",
    })
    units = manifest.declared_units(components)
    assert [unit.name for unit in units] == ["prompt_upsampler", "text_encoder", "transformer", "vae"]
    upsampled = plan_requirements(units)
    assert upsampled["staged"]["vram_mib"] == upsampled["streamed"]["vram_mib"] == 7118 + 3072 + 768
    assert manifest.upsampler_activation("prompt_upsampler-flux3-pup-w4a8", megapixel) == (3072 + 300) * megapixel
    # The small decoder takes the place of the model's VAE.
    units = manifest.declared_units(CATALOG.select(manifest.DEFAULT_MODEL, {"vae_decoder": "small"})[1])
    assert [unit.name for unit in units] == ["text_encoder", "transformer", "vae"]
    assert units[-1].fixed_bytes == 119 * megapixel


def test_provider_manifest_shape(capsys) -> None:
    assert cli.main(["manifest", "provider", "--include-supported-models"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["runtime"] == "image-generation-flux" and payload["provider"] == "flux"
    assert payload["default_model"] == manifest.DEFAULT_MODEL
    sampler = payload["sampler"]
    assert sampler["kind"] == "model"
    assert sampler["default_models_by_family"] == {"flux2": "flux2-klein-4b", "flux3": "flux3-klein"}
    assert sampler["flux2"] == {"distilled_steps": 4, "base_default_steps": 50, "base_default_guidance_scale": 4.0}
    assert sampler["flux3"]["distilled_step_range"] == [4, 16] and sampler["flux3"]["base_default_guidance_scale"] == 3.5
    assert payload["features"]["supports_negative_prompt"] is True
    assert payload["features"]["supports_edit_bbox"] is True and payload["features"]["max_boxes"] == 16
    assert payload["features"]["supports_prompt_enhancer"] is True
    assert payload["features"]["distilled_models_fix_sampler"] is True
    assert payload["server"]["protocol"] == "image-generation-v1"
    assert [item["id"] for item in payload["supported_models"]] == list(manifest.SUPPORTED_MODEL_IDS)
    by_id = {item["id"]: item for item in payload["supported_models"]}
    assert "negative_prompt" in by_id["flux3-klein-base"]["capabilities"]
    assert "negative_prompt" not in by_id["flux3-klein"]["capabilities"]
    assert "layout_boxes" not in by_id["flux2-klein-base-4b"]["capabilities"]
    assert by_id["flux2-klein-base-9b"]["components"] == ["tokenizer-flux2", "scheduler-flux2", "pipeline-index-flux2-klein-base"]
    assert by_id["flux2-klein-4b"]["component_options"]["vae"] == {
        "parameters": ["vae_decoder"],
        "choices": [["full", ["vae-flux2"]], ["small", ["vae-flux2-small-decoder"]]],
    }
    assert by_id["flux2-klein-4b"]["component_options"]["prompt_enhancer"]["choices"] == [["off", None, []]]
    assert by_id["flux3-klein"]["component_options"]["transformer"] == {
        "parameters": ["model_precision"],
        "choices": [
            ["bf16", ["transformer-flux3-klein-bf16"]], ["int8", ["transformer-flux3-klein-int8"]],
            ["nvfp4", ["transformer-flux3-klein-nvfp4"]],
        ],
    }
    components = {item["id"]: item for item in payload["supported_components"]}
    assert set(components) == set(manifest.COMPONENTS)
    assert components["transformer-flux3-klein-nvfp4"]["quantization"] == "nvfp4"
    assert components["transformer-flux3-klein-nvfp4"]["gated"] is True and "gated" not in components["vae-flux2"]
    assert components["prompt_upsampler-flux3-pup-abliterated-bf16"]["variant"] == "abliterated"
    assert "parameters" not in payload
    rendered = PACKAGE.parents[1] / "manifests"
    assert (rendered / "image-generation-flux.json").is_file()
    assert sorted(path.name for path in rendered.iterdir()) == ["image-generation-flux.json"]
    assert cli.main(["manifest", "provider"]) == 0
    assert not {"supported_models", "supported_components"} & set(json.loads(capsys.readouterr().out))


def test_models_list_derives_models_from_the_downloaded_components(tmp_path: Path, monkeypatch, capsys) -> None:
    root = tmp_path / "image_generation_flux"
    monkeypatch.setattr(cli, "model_scan_rules", lambda _root: manifest.model_scan_rules(root))

    def listed() -> tuple[dict, dict]:
        assert cli.main(["models", "list", "--validated"]) == 0
        payload = json.loads(capsys.readouterr().out)
        return {item["id"]: item for item in payload["models"]}, {item["id"]: item for item in payload["components"]}

    for role, component_id in CATALOG.select("flux2-klein-4b", {})[1].items():
        if role != "pipeline_index":
            _materialize_component(root, component_id)
    models, components = listed()
    assert set(models) == set(manifest.MODELS_BY_ID) and set(components) == set(manifest.COMPONENTS)
    assert models["flux2-klein-4b"]["downloaded"] is False
    assert components["vae-flux2"]["downloaded"] is True and components["vae-flux2"]["path"].endswith("components/vae-flux2")
    assert components["pipeline-index-flux2-klein"]["downloaded"] is False
    assert "path" not in components["pipeline-index-flux2-klein"]
    _materialize_component(root, "pipeline-index-flux2-klein")
    models, _components = listed()
    assert models["flux2-klein-4b"]["downloaded"] is True and "path" not in models["flux2-klein-4b"]
    assert models["flux2-klein-base-4b"]["downloaded"] is False and models["flux3-klein"]["downloaded"] is False
    # Any row of every slot will do: the INT8 weights beside the FLUX 3 VAE and the model's pipeline index.
    for component_id in ("transformer-flux3-klein-int8", "text_encoder-qwen3vl-4b-int8", "vae-flux3", "pipeline-index-flux3-klein"):
        _materialize_component(root, component_id)
    assert listed()[0]["flux3-klein"]["downloaded"] is True
    catalog = manifest.component_catalog(root)
    assert catalog.model_ready("flux3-klein")
    assert catalog.missing(catalog.select("flux3-klein", {})[1].values()) == (
        "transformer-flux3-klein-bf16", "text_encoder-qwen3vl-4b-bf16",
    )
    assert cli.main(["models", "list", "--custom"]) == 0
    assert json.loads(capsys.readouterr().out)["models"] == []


def test_models_pull_downloads_what_the_options_select_and_named_components(models_root: Path, requested: list) -> None:
    _materialize_component(models_root, "tokenizer-flux2")
    assert cli.main([
        "models", "pull", "--model", "flux2-klein-4b", "--text-encoder-precision", "fp4", "--vae-decoder", "small",
        "--component", "vae-flux2",
    ]) == 0
    flux2 = {
        "tokenizer-flux2", "transformer-flux2-klein-4b-bf16", "text_encoder-qwen3-4b-fp4", "vae-flux2-small-decoder",
        "scheduler-flux2", "pipeline-index-flux2-klein", "vae-flux2",
    }
    assert _downloaded(models_root) == flux2
    assert not any(filename.startswith("tokenizer/") for _repo, filename, _revision in requested)
    count = len(requested)
    assert cli.main(["models", "pull", "--component", "vae-flux2"]) == 0
    assert len(requested) == count
    # A FLUX 3 model's default options, with the abliterated prompt upsampler.
    assert cli.main(["models", "pull", "--model", "flux3-klein-base", "--prompt-enhancer", "abliterated"]) == 0
    assert _downloaded(models_root) == flux2 | {
        "transformer-flux3-klein-base-bf16", "text_encoder-qwen3vl-4b-bf16", "vae-flux3",
        "prompt_upsampler-flux3-pup-abliterated-bf16", "pipeline-index-flux3-klein-base",
    }
    count = len(requested)
    assert cli.main(["models", "pull"]) == 20
    assert cli.main(["models", "pull", "--model", "nope"]) == 20
    assert cli.main(["models", "pull", "--text-encoder", "abliterated"]) == 20
    assert cli.main(["models", "pull", "--model", "flux2-klein-4b", "--prompt-enhancer", "official"]) == 20
    assert cli.main(["models", "pull", "--model", "flux3-klein", "--vae-decoder", "small"]) == 20
    assert len(requested) == count


def test_models_prefetch_downloads_the_default_options_of_the_default_model(models_root: Path, requested: list) -> None:
    assert cli.main(["models", "prefetch"]) == 0
    assert _downloaded(models_root) == set(CATALOG.select(manifest.DEFAULT_MODEL, {})[1].values())
    with pytest.raises(SystemExit) as exc:
        cli.main(["models", "prefetch", "--providers", "image-generation:nope"])
    assert exc.value.code == 2


def test_components_are_fetched_from_their_pinned_sources(tmp_path: Path, requested: list) -> None:
    catalog = manifest.component_catalog(tmp_path)
    assert catalog.pull(("transformer-flux3-klein-int8",)) == ("transformer-flux3-klein-int8",)
    target = catalog.directory("transformer-flux3-klein-int8")
    assert requested == [
        (manifest.F3_COMFY_REPO, "diffusion_models/flux3-image-klein-int8-convrot.safetensors", manifest.F3_COMFY_REVISION),
        (manifest.F3_REPO, "transformer/config.json", manifest.F3_REVISION),
    ]
    assert (target / "config.json").is_file() and (target / "flux3-image-klein-int8-convrot.safetensors").is_file()
    assert catalog.ready("transformer-flux3-klein-int8")
    assert catalog.weight_files("transformer-flux3-klein-int8") == (
        target / "flux3-image-klein-int8-convrot.safetensors",
    )
    requested.clear()
    catalog.pull(("text_encoder-qwen3-8b-fp8",))
    assert requested == [
        (manifest.COMFY_K9_REPO, "split_files/text_encoders/qwen_3_8b_fp8mixed.safetensors", manifest.COMFY_K9_REVISION),
        (manifest.K9_REPO, "text_encoder/config.json", manifest.K9_REVISION),
    ]
    requested.clear()
    catalog.pull(("text_encoder-qwen3-4b-abliterated-bf16",))
    assert {item[0] for item in requested} == {manifest.QWEN3_4B_ABLITERATED_REPO}
    assert all("/" not in item[1] for item in requested)
    assert len(catalog.weight_files("text_encoder-qwen3-4b-abliterated-bf16")) == 2


def test_a_failed_download_of_a_gated_component_explains_the_license(tmp_path: Path, monkeypatch) -> None:
    import huggingface_hub

    def failing_download(**_kwargs: object) -> str:
        raise RuntimeError("401 Client Error: Unauthorized")

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", failing_download)
    catalog = manifest.component_catalog(tmp_path)
    with pytest.raises(ProviderExecutionError, match="its repository is gated") as gated:
        catalog.pull(("transformer-flux2-klein-9b-bf16",))
    assert "HF_TOKEN" in str(gated.value)
    with pytest.raises(ProviderExecutionError) as public:
        catalog.pull(("transformer-flux2-klein-4b-bf16",))
    assert "gated" not in str(public.value)


def test_management_commands_run_in_subprocess(tmp_path: Path) -> None:
    env = {"MODOFORGE_MODELS_DIR": str(tmp_path), "PATH": "/usr/bin:/bin"}
    common_src = PACKAGE.parents[3] / "runtime-common" / "src"
    env["PYTHONPATH"] = os.pathsep.join((str(PACKAGE.parent), str(common_src)))
    result = subprocess.run(
        [sys.executable, "-m", "modoforge_image_generation_flux_runtime", "loras", "list"],
        check=False, capture_output=True, text=True, env=env,
    )
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)["loras"] == []
    assert (tmp_path / "image_generation_flux" / "loras").is_dir()
    assert (tmp_path / "image_generation_flux" / "components").is_dir()
    result = subprocess.run(
        [sys.executable, "-m", "modoforge_image_generation_flux_runtime", "doctor"],
        check=False, capture_output=True, text=True, env=env,
    )
    assert "model flux3-klein: MISSING transformer-flux3-klein-bf16" in result.stdout
    assert "component prompt_upsampler-flux3-pup-abliterated-bf16: MISSING" in result.stdout
    assert "HF_TOKEN: absent" in result.stdout


def test_environment_doctor_checks_dependencies_without_weights(tmp_path, monkeypatch, capsys):
    from modoforge_image_generation_flux_runtime.providers import provider

    monkeypatch.setenv("MODOFORGE_MODELS_DIR", str(tmp_path))
    monkeypatch.setattr(provider, "INFERENCE_MODULES", ("json",))
    monkeypatch.setattr(cli.doctor, "kernel_report", lambda: {
        "backends": {}, "native": [], "fallback": [], "cuda_capability": None, "version": "test",
    })
    assert cli.main(["doctor", "--environment-only"]) == 0
    out = capsys.readouterr().out
    assert "provider flux: OK" in out
    assert "component " not in out and "lora " not in out
    monkeypatch.setattr(provider, "INFERENCE_MODULES", ("missing_modoforge_test_module",))
    assert cli.main(["doctor", "--environment-only"]) == 1
    assert "missing_modoforge_test_module" in capsys.readouterr().out

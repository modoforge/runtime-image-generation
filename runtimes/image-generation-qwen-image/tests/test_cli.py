from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import modoforge_image_generation_qwen_image_runtime.cli as cli
import modoforge_image_generation_qwen_image_runtime.manifest as manifest
import pytest
from modoforge_image_generation_qwen_image_runtime.runtime import RUNTIME
from modoforge_runtime_common.memory_plan import declaration_problems, plan_requirements
from modoforge_runtime_common.runtime_cli import RuntimeCLI

PACKAGE = Path(__file__).resolve().parents[1] / "src" / "modoforge_image_generation_qwen_image_runtime"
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
    root = tmp_path / "image_generation_qwen_image"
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
            "import sys; import modoforge_image_generation_qwen_image_runtime.commands.server; "
            "assert 'fastapi' not in sys.modules; assert 'uvicorn' not in sys.modules; "
            "assert 'torch' not in sys.modules; assert 'diffusers' not in sys.modules",
        ],
        check=False, capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stderr


def test_runtime_and_cli_use_canonical_architecture() -> None:
    assert RUNTIME.name == "image-generation-qwen-image"
    assert RUNTIME.models_root.name == "image_generation_qwen_image"
    assert RUNTIME.provider_identities() == (("image-generation", "qwen-image-2.1"),)
    assert isinstance(cli.build_cli(), RuntimeCLI)
    for name in ("runtime.py", "param.py", "manifest.py", "cli.py", "device.py"):
        assert (PACKAGE / name).is_file()
    assert not (PACKAGE / "errors.py").exists()
    for name in (
        "provider.py", "components.py", "lora.py", "canvas.py", "weights.py", "request.py",
    ):
        assert (PACKAGE / "providers" / name).is_file()
    # Component downloads and the ``models`` download commands live in runtime-common.
    for name in ("bundle_build.py", "gguf.py", "downloads.py"):
        assert not (PACKAGE / "providers" / name).exists()
    for name in ("models_build_bundle.py", "models_pull.py", "models_prefetch.py"):
        assert not (PACKAGE / "commands" / name).exists()
    parser = cli.build_cli().parser
    with pytest.raises(SystemExit):
        parser.parse_args(["models", "build-bundle", "--model", manifest.DEFAULT_MODEL])
    server_args = parser.parse_args([
        "server", "run", "--state-file", "/tmp/state.json", "--parent-pid", "0", "--transport", "tcp",
    ])
    assert (server_args.command, server_args.server_command) == ("server", "run")
    assert server_args.model == manifest.DEFAULT_MODEL
    # Component options stay unset on the command line; the model's tables complete them.
    assert {getattr(server_args, key) for key in manifest.COMPONENT_OPTION_KEYS} == {None}
    enhanced = parser.parse_args([
        "server", "run", "--state-file", "/tmp/s.json", "--parent-pid", "0", "--transport", "tcp",
        "--prompt-enhancer", "official", "--prompt-enhancer-precision", "w4a8",
    ])
    assert (enhanced.prompt_enhancer, enhanced.prompt_enhancer_precision) == ("official", "w4a8")
    with pytest.raises(SystemExit):
        parser.parse_args(["server", "run", "--state-file", "/tmp/s.json", "--parent-pid", "0", "--transport", "tcp", "--prompt-enhancer", "staged"])
    generate_args = parser.parse_args([
        "generate", "--prompt", "p", "--output", "/tmp/o.png", "--lora", "style:0.8",
        "--reference", "/tmp/a.png", "--aspect-ratio", "16:9", "--no-kv-cache",
        "--model", "qwen-image-2.1", "--model-precision", "nvfp4-t3", "--text-encoder", "heretic",
        "--text-encoder-precision", "nvfp4",
    ])
    assert generate_args.lora == ["style:0.8"] and generate_args.reference == ["/tmp/a.png"]
    assert generate_args.aspect_ratio == "16:9" and generate_args.kv_cache is False
    assert generate_args.num_inference_steps is None and generate_args.true_cfg_scale is None
    assert (generate_args.model_precision, generate_args.text_encoder, generate_args.text_encoder_precision) == (
        "nvfp4-t3", "heretic", "nvfp4",
    )
    with pytest.raises(SystemExit):
        parser.parse_args(["generate", "--prompt", "p", "--output", "/tmp/o.png", "--model", "qwen-image-3"])
    with pytest.raises(SystemExit):
        parser.parse_args(["generate", "--output", "/tmp/o.png"])
    with pytest.raises(SystemExit):
        parser.parse_args(["generate", "--prompt", "p", "--output", "/tmp/o.png", "--resolution-tier", "3K"])


def test_manifest_models_and_component_options_are_consistent() -> None:
    assert manifest.SUPPORTED_MODEL_IDS == ("qwen-image-2.1", "qwen-image-2.1-turbo")
    assert manifest.DEFAULT_MODEL in manifest.MODELS_BY_ID
    assert manifest.COMPONENT_OPTION_KEYS == (
        "model_precision", "text_encoder", "text_encoder_precision", "prompt_enhancer", "prompt_enhancer_precision",
    )
    selectable: set[str] = set()
    for spec in manifest.SUPPORTED_MODELS:
        assert spec["components"] == manifest.WORKFLOW_COMPONENTS[spec["workflow"]]
        assert spec["distilled"] == (spec["workflow"] == "turbo")
        assert spec["status"] == "implemented" and spec["commercial_use"] is False and spec["download_gb"] > 0
        slots = spec["component_options"]
        assert tuple(slots) == ("transformer", "text_encoder", "prompt_enhancer")
        # Every row carries the values its components declare about themselves.
        for precision, (transformer,) in slots["transformer"]["choices"]:
            facts = manifest.COMPONENTS[transformer]
            assert (facts["kind"], facts["workflow"], facts["precision"]) == ("transformer", spec["workflow"], precision)
        for variant, precision, (text_encoder,) in slots["text_encoder"]["choices"]:
            facts = manifest.COMPONENTS[text_encoder]
            assert (facts["kind"], facts["variant"], facts["precision"]) == ("text_encoder", variant, precision)
        assert slots["prompt_enhancer"]["choices"][0] == ("off", None, ())
        for _variant, precision, rewriters in slots["prompt_enhancer"]["choices"][1:]:
            assert [manifest.COMPONENTS[name]["task"] for name in rewriters] == ["t2i", "i2i"]
            assert {manifest.COMPONENTS[name]["precision"] for name in rewriters} == {precision}
        selectable.update(name for slot in slots.values() for row in slot["choices"] for name in row[-1])
    # Every weight file is reachable through an option, everything else through a model's fixed components.
    fixed = {name for spec in manifest.SUPPORTED_MODELS for name in spec["components"]}
    assert selectable | fixed == set(manifest.COMPONENTS) and not selectable & fixed
    assert {manifest.COMPONENTS[name]["kind"] for name in selectable} == {"transformer", "text_encoder", "prompt_rewriter"}
    assert [item["id"] for item in manifest.SUPPORTED_COMPONENTS] == list(manifest.COMPONENTS)
    # NVFP4 transformers exist for the base model only.
    assert [row[0] for row in manifest.TRANSFORMER_CHOICES["turbo"]] == ["int8", "bf16"]
    # Every text encoder is Apache-2.0 (official == Qwen3-VL-8B-Instruct); the DiT keeps the research license.
    for spec in manifest.COMPONENTS.values():
        assert spec["license"] == ("Apache-2.0" if spec["kind"] == "text_encoder" else manifest.QWEN_RESEARCH_LICENSE)
    for component_id, spec in manifest.COMPONENTS.items():
        assert spec["sources"] and all(item["revision"] and item["files"] for item in spec["sources"])
        # bf16 components are diffusers shards; every quantized one is a Comfy-format single file.
        assert (spec["format"] == manifest.FORMAT_COMFY) == ("quantization" in spec)
        if spec["format"] == manifest.FORMAT_COMFY:
            files = CATALOG.files(component_id)
            assert files[0].endswith(".safetensors") and "config.json" in files and spec["quantization"]
            assert CATALOG.weight_files(component_id) == (CATALOG.directory(component_id) / files[0],)
    # Official bf16 components list their shards in order for the same loader.
    shards = CATALOG.weight_files("text_encoder-qwen3vl8b-bf16")
    assert len(shards) > 1 and [path.name for path in shards] == sorted(path.name for path in shards)


@pytest.mark.parametrize(("model", "options", "transformer", "text_encoder"), [
    ("qwen-image-2.1", {}, "transformer-2.1-int8", "text_encoder-qwen3vl8b-int8"),
    ("qwen-image-2.1", {"model_precision": "bf16", "text_encoder_precision": "bf16"}, "transformer-2.1-bf16", "text_encoder-qwen3vl8b-bf16"),
    ("qwen-image-2.1", {"text_encoder_precision": "w4a8"}, "transformer-2.1-int8", "text_encoder-qwen3vl8b-w4a8"),
    ("qwen-image-2.1", {"model_precision": "nvfp4", "text_encoder_precision": "w4a8"}, "transformer-2.1-nvfp4", "text_encoder-qwen3vl8b-w4a8"),
    ("qwen-image-2.1", {"model_precision": "nvfp4-t3", "text_encoder_precision": "w4a8"}, "transformer-2.1-nvfp4-t3", "text_encoder-qwen3vl8b-w4a8"),
    ("qwen-image-2.1", {"model_precision": "bf16", "text_encoder": "heretic", "text_encoder_precision": "bf16"}, "transformer-2.1-bf16", "text_encoder-heretic-bf16"),
    ("qwen-image-2.1", {"text_encoder": "heretic"}, "transformer-2.1-int8", "text_encoder-heretic-int8"),
    ("qwen-image-2.1", {"text_encoder": "heretic", "text_encoder_precision": "w4a8"}, "transformer-2.1-int8", "text_encoder-heretic-w4a8"),
    ("qwen-image-2.1", {"model_precision": "nvfp4", "text_encoder": "heretic", "text_encoder_precision": "nvfp4"}, "transformer-2.1-nvfp4", "text_encoder-heretic-nvfp4"),
    ("qwen-image-2.1", {"model_precision": "nvfp4-t3", "text_encoder": "heretic", "text_encoder_precision": "nvfp4"}, "transformer-2.1-nvfp4-t3", "text_encoder-heretic-nvfp4"),
    ("qwen-image-2.1-turbo", {}, "transformer-2.1-turbo-int8", "text_encoder-qwen3vl8b-int8"),
    ("qwen-image-2.1-turbo", {"model_precision": "bf16", "text_encoder_precision": "bf16"}, "transformer-2.1-turbo-bf16", "text_encoder-qwen3vl8b-bf16"),
    ("qwen-image-2.1-turbo", {"text_encoder_precision": "w4a8"}, "transformer-2.1-turbo-int8", "text_encoder-qwen3vl8b-w4a8"),
    ("qwen-image-2.1-turbo", {"model_precision": "bf16", "text_encoder": "heretic", "text_encoder_precision": "bf16"}, "transformer-2.1-turbo-bf16", "text_encoder-heretic-bf16"),
    ("qwen-image-2.1-turbo", {"text_encoder": "heretic"}, "transformer-2.1-turbo-int8", "text_encoder-heretic-int8"),
    ("qwen-image-2.1-turbo", {"text_encoder": "heretic", "text_encoder_precision": "w4a8"}, "transformer-2.1-turbo-int8", "text_encoder-heretic-w4a8"),
])
def test_component_options_select_the_components_by_role(model: str, options: dict, transformer: str, text_encoder: str) -> None:
    completed, components = CATALOG.select(model, options)
    vae, processor, scheduler, index = manifest.MODELS_BY_ID[model]["components"]
    assert components == {
        "transformer": transformer, "text_encoder": text_encoder,
        "vae": vae, "processor": processor, "scheduler": scheduler, "pipeline_index": index,
    }
    assert tuple(completed) == manifest.COMPONENT_OPTION_KEYS
    assert (completed["prompt_enhancer"], completed["prompt_enhancer_precision"]) == ("off", None)
    assert completed["model_precision"] == manifest.COMPONENTS[transformer]["precision"]
    assert (completed["text_encoder"], completed["text_encoder_precision"]) == (
        manifest.COMPONENTS[text_encoder]["variant"], manifest.COMPONENTS[text_encoder]["precision"],
    )


def test_prompt_enhancer_selects_the_rewriters_of_both_tasks() -> None:
    completed, components = CATALOG.select(manifest.DEFAULT_MODEL, {"prompt_enhancer": "official"})
    assert completed["prompt_enhancer_precision"] == "int8"
    assert list(components)[2:4] == ["prompt_rewriter_t2i", "prompt_rewriter_i2i"]
    assert components["prompt_rewriter_i2i"] == "prompt_rewriter-pe-i2i-int8"
    _completed, components = CATALOG.select(
        manifest.DEFAULT_MODEL, {"prompt_enhancer": "official", "prompt_enhancer_precision": "w4a8"},
    )
    assert components["prompt_rewriter_t2i"] == "prompt_rewriter-pe-t2i-w4a8"


def test_components_declare_their_memory_and_models_derive_what_each_plan_needs() -> None:
    for component_id, spec in manifest.COMPONENTS.items():
        if spec["kind"] in manifest.UNIT_DEMANDS:
            assert declaration_problems(spec) == [], component_id
        else:
            assert "memory" not in spec and "memory_plans" not in spec
    # Block stacks may stream; the VAE and the rewriters only run whole.
    assert manifest.COMPONENTS["transformer-2.1-int8"]["memory_plans"] == ("resident", "staged", "streamed")
    assert manifest.COMPONENTS["vae"]["memory_plans"] == ("resident", "staged")
    assert manifest.COMPONENTS["prompt_rewriter-pe-t2i-w4a8"]["memory_plans"] == ("resident", "staged")
    assert manifest.COMPONENTS["prompt_rewriter-pe-i2i-w4a8"]["memory"]["vision_pixels"] == 1024 * 1024
    assert "vision_pixels" not in manifest.COMPONENTS["prompt_rewriter-pe-t2i-w4a8"]["memory"]
    for spec in manifest.SUPPORTED_MODELS:
        assert tuple(spec["memory"]) == spec["memory_plans"] == ("resident", "staged", "streamed")
        needs = [spec["memory"][level]["vram_mib"] for level in spec["memory_plans"]]
        assert needs == sorted(needs, reverse=True)
    default = manifest.MODELS_BY_ID[manifest.DEFAULT_MODEL]["memory"]
    # Resident: every component beside the largest activation, the VAE decoding a megapixel whole.
    assert default["resident"]["vram_mib"] == (2881 + 6630) + (260 + 6662) + 645 + 8400 + 768
    # Staged: the INT8 encoder whole (trunk + 36 layers) with its activation, plus the device margin.
    assert default["staged"] == {"vram_mib": 2881 + 6630 + 1024 + 768, "ram_mib": 4096}
    # Streamed: the encoder on its trunk with two layers in flight; the DiT's blocks wait in host RAM.
    assert default["streamed"] == {"vram_mib": 2881 + 2 * 185 + 1024 + 768, "ram_mib": 6662 + 4096}
    # A rewriter only runs whole, so its precision sets the floor: W4A8 weights, generation and one megapixel of image.
    _options, components = CATALOG.select(
        manifest.DEFAULT_MODEL, {"prompt_enhancer": "official", "prompt_enhancer_precision": "w4a8"},
    )
    units = manifest.declared_units(components)
    assert [unit.name for unit in units] == ["prompt_rewriter_t2i", "prompt_rewriter_i2i", "text_encoder", "transformer", "vae"]
    assert plan_requirements(units)["streamed"]["vram_mib"] == 7118 + 3072 + 1200 + 768


def test_provider_manifest_shape(capsys) -> None:
    assert cli.main(["manifest", "provider", "--include-supported-models"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["runtime"] == "image-generation-qwen-image"
    assert payload["provider"] == "qwen-image-2.1"
    assert payload["default_model"] == manifest.DEFAULT_MODEL
    assert payload["sampler"]["distilled_steps"] == 8
    assert payload["server"]["protocol"] == "image-generation-v1"
    assert payload["features"]["supports_editing"] is True
    assert payload["features"]["max_edit_input_images"] == 10
    assert payload["sampler"] == {"kind": "model", "base_default_steps": 40, "distilled_steps": 8}
    assert [item["id"] for item in payload["supported_models"]] == ["qwen-image-2.1", "qwen-image-2.1-turbo"]
    turbo = payload["supported_models"][1]
    assert turbo["components"] == ["vae-turbo", "processor-turbo", "scheduler-turbo", "pipeline-index-turbo"]
    assert turbo["component_options"]["transformer"] == {
        "parameters": ["model_precision"],
        "choices": [["int8", ["transformer-2.1-turbo-int8"]], ["bf16", ["transformer-2.1-turbo-bf16"]]],
    }
    assert turbo["component_options"]["prompt_enhancer"]["choices"][0] == ["off", None, []]
    components = {item["id"]: item for item in payload["supported_components"]}
    assert set(components) == set(manifest.COMPONENTS)
    assert components["text_encoder-heretic-nvfp4"]["quantization"] == "nvfp4" and components["vae"]["size_gb"] == 1.4
    assert "parameters" not in payload
    assert cli.main(["manifest", "provider"]) == 0
    assert not {"supported_models", "supported_components"} & set(json.loads(capsys.readouterr().out))


def test_models_list_derives_models_from_the_downloaded_components(tmp_path: Path, monkeypatch, capsys) -> None:
    root = tmp_path / "image_generation_qwen_image"
    monkeypatch.setattr(cli, "model_scan_rules", lambda _root: manifest.model_scan_rules(root))

    def listed() -> tuple[dict, dict]:
        assert cli.main(["models", "list", "--validated"]) == 0
        payload = json.loads(capsys.readouterr().out)
        return {item["id"]: item for item in payload["models"]}, {item["id"]: item for item in payload["components"]}

    base = CATALOG.select("qwen-image-2.1", {})[1]
    for role, component_id in base.items():
        if role != "pipeline_index":
            _materialize_component(root, component_id)
    models, components = listed()
    assert set(models) == set(manifest.MODELS_BY_ID) and set(components) == set(manifest.COMPONENTS)
    assert models["qwen-image-2.1"]["downloaded"] is False
    assert components["vae"]["downloaded"] is True and components["vae"]["path"].endswith("components/vae")
    assert components["pipeline-index-2.1"]["downloaded"] is False and "path" not in components["pipeline-index-2.1"]
    _materialize_component(root, "pipeline-index-2.1")
    models, _components = listed()
    assert models["qwen-image-2.1"]["downloaded"] is True and "path" not in models["qwen-image-2.1"]
    assert models["qwen-image-2.1-turbo"]["downloaded"] is False
    # The text encoder is shared; any transformer of the turbo model beside its own fixed components will do.
    for component_id in (*manifest.MODELS_BY_ID["qwen-image-2.1-turbo"]["components"], "transformer-2.1-turbo-bf16"):
        _materialize_component(root, component_id)
    assert listed()[0]["qwen-image-2.1-turbo"]["downloaded"] is True
    catalog = manifest.component_catalog(root)
    assert catalog.model_ready("qwen-image-2.1-turbo")
    assert catalog.missing(catalog.select("qwen-image-2.1-turbo", {})[1].values()) == ("transformer-2.1-turbo-int8",)
    assert cli.main(["models", "list", "--custom"]) == 0
    assert json.loads(capsys.readouterr().out)["models"] == []


def test_models_pull_downloads_what_the_options_select_and_named_components(models_root: Path, requested: list) -> None:
    _materialize_component(models_root, "vae")
    assert cli.main([
        "models", "pull", "--model", "qwen-image-2.1", "--model-precision", "bf16", "--text-encoder-precision", "bf16",
        "--component", "text_encoder-heretic-w4a8",
    ]) == 0
    base = {
        "vae", "transformer-2.1-bf16", "text_encoder-qwen3vl8b-bf16", "processor", "scheduler", "pipeline-index-2.1",
        "text_encoder-heretic-w4a8",
    }
    assert _downloaded(models_root) == base
    count = len(requested)
    assert cli.main(["models", "pull", "--component", "text_encoder-heretic-w4a8"]) == 0
    assert len(requested) == count
    # The turbo model's default options, with both rewriters.
    assert cli.main(["models", "pull", "--model", "qwen-image-2.1-turbo", "--prompt-enhancer", "official"]) == 0
    assert _downloaded(models_root) == base | {
        "transformer-2.1-turbo-int8", "text_encoder-qwen3vl8b-int8", "prompt_rewriter-pe-t2i-int8",
        "prompt_rewriter-pe-i2i-int8", "vae-turbo", "processor-turbo", "scheduler-turbo", "pipeline-index-turbo",
    }
    count = len(requested)
    assert cli.main(["models", "pull"]) == 20
    assert cli.main(["models", "pull", "--model", "nope"]) == 20
    assert cli.main(["models", "pull", "--text-encoder", "heretic"]) == 20
    assert cli.main(["models", "pull", "--model", "qwen-image-2.1-turbo", "--model-precision", "nvfp4"]) == 20
    assert cli.main(["models", "pull", "--model", "qwen-image-2.1", "--text-encoder-precision", "nvfp4"]) == 20
    assert len(requested) == count


def test_models_prefetch_downloads_the_default_options_of_the_default_model(models_root: Path, requested: list) -> None:
    assert cli.main(["models", "prefetch"]) == 0
    assert _downloaded(models_root) == set(CATALOG.select(manifest.DEFAULT_MODEL, {})[1].values())
    with pytest.raises(SystemExit) as exc:
        cli.main(["models", "prefetch", "--providers", "image-generation:nope"])
    assert exc.value.code == 2


def test_components_are_fetched_from_their_pinned_sources(tmp_path: Path, requested: list) -> None:
    catalog = manifest.component_catalog(tmp_path)
    assert catalog.pull(("transformer-2.1-turbo-int8",)) == ("transformer-2.1-turbo-int8",)
    target = catalog.directory("transformer-2.1-turbo-int8")
    assert requested == [
        (manifest.COMFY_REPO, "diffusion_models/qwen_image_2.1_turbo_int8_convrot.safetensors", manifest.COMFY_REVISION),
        (manifest.TURBO_REPO, "transformer/config.json", manifest.TURBO_REVISION),
    ]
    assert (target / "qwen_image_2.1_turbo_int8_convrot.safetensors").is_file() and (target / "config.json").is_file()
    assert catalog.ready("transformer-2.1-turbo-int8")
    assert catalog.weight_files("transformer-2.1-turbo-int8") == (
        target / "qwen_image_2.1_turbo_int8_convrot.safetensors",
    )
    requested.clear()
    catalog.pull(("text_encoder-heretic-nvfp4",))
    assert requested == [
        (manifest.HERETIC_NVFP4_REPO, "qwen3vl_8b_nvfp4_heretic.safetensors", manifest.HERETIC_NVFP4_REVISION),
        (manifest.HERETIC_REPO, "config.json", manifest.HERETIC_REVISION),
        (manifest.HERETIC_REPO, "generation_config.json", manifest.HERETIC_REVISION),
        (manifest.HERETIC_REPO, "LICENSE", manifest.HERETIC_REVISION),
        (manifest.HERETIC_REPO, "NOTICE", manifest.HERETIC_REVISION),
    ]


def test_derived_build_tooling_is_gone() -> None:
    assert not (PACKAGE.parents[1] / "scripts" / "derived-bundles.sh").exists()
    assert not hasattr(manifest, "DERIVED_REPO") and not hasattr(manifest, "FORMAT_GGUF")


def test_management_commands_run_in_subprocess(tmp_path: Path) -> None:
    env = {"MODOFORGE_MODELS_DIR": str(tmp_path), "PATH": "/usr/bin:/bin"}
    common_src = PACKAGE.parents[3] / "runtime-common" / "src"
    env["PYTHONPATH"] = os.pathsep.join((str(PACKAGE.parent), str(common_src)))
    result = subprocess.run(
        [sys.executable, "-m", "modoforge_image_generation_qwen_image_runtime", "loras", "list"],
        check=False, capture_output=True, text=True, env=env,
    )
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)["loras"] == []
    assert (tmp_path / "image_generation_qwen_image" / "loras").is_dir()

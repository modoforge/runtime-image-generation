"""CLI, manifest, and component catalogue tests for modoforge-image-generation-qwen-image-runtime."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import huggingface_hub
import pytest

import modoforge_image_generation_qwen_image_runtime
import modoforge_image_generation_qwen_image_runtime.cli as cli
import modoforge_image_generation_qwen_image_runtime.manifest as manifest
import modoforge_runtime_common
from modoforge_image_generation_qwen_image_runtime.runtime import RUNTIME
from modoforge_runtime_common.memory_plan import declaration_problems, plan_requirements
from modoforge_runtime_common.runtime_cli import RuntimeCLI

CATALOG = manifest.component_catalog(Path("/models"))


def _downloaded(root: Path) -> set[str]:
    catalog = manifest.component_catalog(root)
    return {name for name in manifest.COMPONENTS if catalog.ready(name)}


def _subprocess_env(models_dir: Path) -> dict[str, str]:
    runtime_src = Path(modoforge_image_generation_qwen_image_runtime.__file__).resolve().parents[1]
    common_src = Path(modoforge_runtime_common.__file__).resolve().parents[1]
    return {
        "MODOFORGE_HOME": str(models_dir / ".modoforge"),
        "MODOFORGE_MODELS_DIR": str(models_dir),
        "PATH": "/usr/bin:/bin",
        "PYTHONPATH": os.pathsep.join((str(runtime_src), str(common_src))),
    }


@pytest.fixture
def requested(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, str, str]]:
    """Replace Hugging Face downloads with an in-memory recorder."""
    calls: list[tuple[str, str, str]] = []

    def fake_download(*, repo_id: str, filename: str, revision: str, local_dir: Path) -> str:
        calls.append((repo_id, filename, revision))
        path = Path(local_dir) / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"x")
        return str(path)

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", fake_download)
    return calls


def test_server_command_import_does_not_load_web_stack(tmp_path: Path) -> None:
    result = subprocess.run(
        [
            sys.executable, "-c",
            "import sys; import modoforge_image_generation_qwen_image_runtime.commands.server; "
            "assert 'fastapi' not in sys.modules; assert 'uvicorn' not in sys.modules; "
            "assert 'torch' not in sys.modules; assert 'diffusers' not in sys.modules",
        ],
        check=False,
        capture_output=True,
        text=True,
        env=_subprocess_env(tmp_path),
    )
    assert result.returncode == 0, result.stderr


def test_runtime_identity_and_cli_parsing() -> None:
    assert RUNTIME.name == "image-generation-qwen-image"
    assert RUNTIME.models_root.name == "image_generation_qwen_image"
    assert RUNTIME.provider_identities() == (("image-generation", "qwen-image-2.1"),)
    assert isinstance(cli.build_cli(), RuntimeCLI)

    parser = cli.build_cli().parser
    server_args = parser.parse_args([
        "server", "run",
        "--state-file", "/tmp/state.json",
        "--parent-pid", "0",
        "--transport", "tcp",
    ])
    assert (server_args.command, server_args.server_command) == ("server", "run")
    assert server_args.model == manifest.DEFAULT_MODEL
    assert {getattr(server_args, key) for key in manifest.COMPONENT_OPTION_KEYS} == {None}

    enhanced = parser.parse_args([
        "server", "run",
        "--state-file", "/tmp/s.json",
        "--parent-pid", "0",
        "--transport", "tcp",
        "--prompt-enhancer", "official",
        "--prompt-enhancer-precision", "w4a8",
    ])
    assert (enhanced.prompt_enhancer, enhanced.prompt_enhancer_precision) == ("official", "w4a8")

    generate_args = parser.parse_args([
        "generate", "--prompt", "p", "--output", "/tmp/o.png",
        "--lora", "style:0.8",
        "--reference", "/tmp/a.png",
        "--aspect-ratio", "16:9",
        "--no-kv-cache",
        "--model", "qwen-image-2.1",
        "--model-precision", "nvfp4-t3",
        "--text-encoder", "heretic",
        "--text-encoder-precision", "nvfp4",
    ])
    assert generate_args.lora == ["style:0.8"]
    assert generate_args.reference == ["/tmp/a.png"]
    assert generate_args.aspect_ratio == "16:9"
    assert generate_args.kv_cache is False
    assert generate_args.num_inference_steps is None
    assert generate_args.true_cfg_scale is None
    assert (
        generate_args.model_precision,
        generate_args.text_encoder,
        generate_args.text_encoder_precision,
    ) == ("nvfp4-t3", "heretic", "nvfp4")

    for bad_argv in (
        ["models", "build-bundle", "--model", manifest.DEFAULT_MODEL],
        [
            "server", "run", "--state-file", "/tmp/s.json",
            "--parent-pid", "0", "--transport", "tcp", "--prompt-enhancer", "staged",
        ],
        ["generate", "--prompt", "p", "--output", "/tmp/o.png", "--model", "qwen-image-3"],
        ["generate", "--output", "/tmp/o.png"],
        ["generate", "--prompt", "p", "--output", "/tmp/o.png", "--resolution-tier", "3K"],
    ):
        with pytest.raises(SystemExit) as exc:
            parser.parse_args(bad_argv)
        assert exc.value.code == 2


def test_manifest_models_and_component_options_are_consistent() -> None:
    assert manifest.SUPPORTED_MODEL_IDS == ("qwen-image-2.1", "qwen-image-2.1-turbo")
    assert manifest.DEFAULT_MODEL in manifest.MODELS_BY_ID
    assert manifest.COMPONENT_OPTION_KEYS == (
        "model_precision",
        "text_encoder",
        "text_encoder_precision",
        "prompt_enhancer",
        "prompt_enhancer_precision",
    )
    selectable: set[str] = set()
    for spec in manifest.SUPPORTED_MODELS:
        assert spec["components"] == manifest.WORKFLOW_COMPONENTS[spec["workflow"]]
        assert spec["distilled"] == (spec["workflow"] == "turbo")
        assert spec["status"] == "implemented"
        assert spec["commercial_use"] is False and spec["download_gb"] > 0
        slots = spec["component_options"]
        assert tuple(slots) == ("transformer", "text_encoder", "prompt_enhancer")
        for precision, (transformer,) in slots["transformer"]["choices"]:
            facts = manifest.COMPONENTS[transformer]
            assert (facts["kind"], facts["workflow"], facts["precision"]) == (
                "transformer", spec["workflow"], precision,
            )
        for variant, precision, (text_encoder,) in slots["text_encoder"]["choices"]:
            facts = manifest.COMPONENTS[text_encoder]
            assert (facts["kind"], facts["variant"], facts["precision"]) == (
                "text_encoder", variant, precision,
            )
        assert slots["prompt_enhancer"]["choices"][0] == ("off", None, ())
        for _variant, precision, rewriters in slots["prompt_enhancer"]["choices"][1:]:
            assert [manifest.COMPONENTS[name]["task"] for name in rewriters] == ["t2i", "i2i"]
            assert {manifest.COMPONENTS[name]["precision"] for name in rewriters} == {precision}
        selectable.update(
            name for slot in slots.values() for row in slot["choices"] for name in row[-1]
        )

    fixed = {name for spec in manifest.SUPPORTED_MODELS for name in spec["components"]}
    assert selectable | fixed == set(manifest.COMPONENTS) and not (selectable & fixed)
    assert {manifest.COMPONENTS[name]["kind"] for name in selectable} == {
        "transformer", "text_encoder", "prompt_rewriter",
    }
    assert [item["id"] for item in manifest.SUPPORTED_COMPONENTS] == list(manifest.COMPONENTS)
    assert [row[0] for row in manifest.TRANSFORMER_CHOICES["turbo"]] == ["int8", "bf16"]
    for spec in manifest.COMPONENTS.values():
        assert spec["license"] == (
            "Apache-2.0" if spec["kind"] == "text_encoder" else manifest.QWEN_RESEARCH_LICENSE
        )
    for component_id, spec in manifest.COMPONENTS.items():
        assert spec["sources"] and all(
            item["revision"] and item["files"] for item in spec["sources"]
        )
        assert (spec["format"] == manifest.FORMAT_COMFY) == ("quantization" in spec)
        if spec["format"] == manifest.FORMAT_COMFY:
            files = CATALOG.files(component_id)
            assert files[0].endswith(".safetensors") and "config.json" in files and spec["quantization"]
            assert CATALOG.weight_files(component_id) == (CATALOG.directory(component_id) / files[0],)

    shards = CATALOG.weight_files("text_encoder-qwen3vl8b-bf16")
    assert len(shards) > 1
    assert [path.name for path in shards] == sorted(path.name for path in shards)


@pytest.mark.parametrize(("model", "options", "transformer", "text_encoder"), [
    ("qwen-image-2.1", {}, "transformer-2.1-int8", "text_encoder-qwen3vl8b-int8"),
    (
        "qwen-image-2.1",
        {"model_precision": "bf16", "text_encoder_precision": "bf16"},
        "transformer-2.1-bf16",
        "text_encoder-qwen3vl8b-bf16",
    ),
    (
        "qwen-image-2.1",
        {"text_encoder_precision": "w4a8"},
        "transformer-2.1-int8",
        "text_encoder-qwen3vl8b-w4a8",
    ),
    (
        "qwen-image-2.1",
        {"model_precision": "nvfp4", "text_encoder_precision": "w4a8"},
        "transformer-2.1-nvfp4",
        "text_encoder-qwen3vl8b-w4a8",
    ),
    (
        "qwen-image-2.1",
        {"model_precision": "nvfp4-t3", "text_encoder_precision": "w4a8"},
        "transformer-2.1-nvfp4-t3",
        "text_encoder-qwen3vl8b-w4a8",
    ),
    (
        "qwen-image-2.1",
        {"model_precision": "bf16", "text_encoder": "heretic", "text_encoder_precision": "bf16"},
        "transformer-2.1-bf16",
        "text_encoder-heretic-bf16",
    ),
    ("qwen-image-2.1", {"text_encoder": "heretic"}, "transformer-2.1-int8", "text_encoder-heretic-int8"),
    (
        "qwen-image-2.1",
        {"text_encoder": "heretic", "text_encoder_precision": "w4a8"},
        "transformer-2.1-int8",
        "text_encoder-heretic-w4a8",
    ),
    (
        "qwen-image-2.1",
        {"model_precision": "nvfp4", "text_encoder": "heretic", "text_encoder_precision": "nvfp4"},
        "transformer-2.1-nvfp4",
        "text_encoder-heretic-nvfp4",
    ),
    (
        "qwen-image-2.1",
        {"model_precision": "nvfp4-t3", "text_encoder": "heretic", "text_encoder_precision": "nvfp4"},
        "transformer-2.1-nvfp4-t3",
        "text_encoder-heretic-nvfp4",
    ),
    ("qwen-image-2.1-turbo", {}, "transformer-2.1-turbo-int8", "text_encoder-qwen3vl8b-int8"),
    (
        "qwen-image-2.1-turbo",
        {"model_precision": "bf16", "text_encoder_precision": "bf16"},
        "transformer-2.1-turbo-bf16",
        "text_encoder-qwen3vl8b-bf16",
    ),
    (
        "qwen-image-2.1-turbo",
        {"text_encoder_precision": "w4a8"},
        "transformer-2.1-turbo-int8",
        "text_encoder-qwen3vl8b-w4a8",
    ),
    (
        "qwen-image-2.1-turbo",
        {"model_precision": "bf16", "text_encoder": "heretic", "text_encoder_precision": "bf16"},
        "transformer-2.1-turbo-bf16",
        "text_encoder-heretic-bf16",
    ),
    (
        "qwen-image-2.1-turbo",
        {"text_encoder": "heretic"},
        "transformer-2.1-turbo-int8",
        "text_encoder-heretic-int8",
    ),
    (
        "qwen-image-2.1-turbo",
        {"text_encoder": "heretic", "text_encoder_precision": "w4a8"},
        "transformer-2.1-turbo-int8",
        "text_encoder-heretic-w4a8",
    ),
])
def test_component_options_select_the_components_by_role(
    model: str, options: dict, transformer: str, text_encoder: str,
) -> None:
    completed, components = CATALOG.select(model, options)
    vae, processor, scheduler, index = manifest.MODELS_BY_ID[model]["components"]
    assert components == {
        "transformer": transformer,
        "text_encoder": text_encoder,
        "vae": vae,
        "processor": processor,
        "scheduler": scheduler,
        "pipeline_index": index,
    }
    assert tuple(completed) == manifest.COMPONENT_OPTION_KEYS
    assert (completed["prompt_enhancer"], completed["prompt_enhancer_precision"]) == ("off", None)
    assert completed["model_precision"] == manifest.COMPONENTS[transformer]["precision"]
    assert (completed["text_encoder"], completed["text_encoder_precision"]) == (
        manifest.COMPONENTS[text_encoder]["variant"],
        manifest.COMPONENTS[text_encoder]["precision"],
    )


def test_prompt_enhancer_selects_the_rewriters_of_both_tasks() -> None:
    completed, components = CATALOG.select(manifest.DEFAULT_MODEL, {"prompt_enhancer": "official"})
    assert completed["prompt_enhancer_precision"] == "int8"
    assert list(components)[2:4] == ["prompt_rewriter_t2i", "prompt_rewriter_i2i"]
    assert components["prompt_rewriter_i2i"] == "prompt_rewriter-pe-i2i-int8"
    _completed, components = CATALOG.select(
        manifest.DEFAULT_MODEL,
        {"prompt_enhancer": "official", "prompt_enhancer_precision": "w4a8"},
    )
    assert components["prompt_rewriter_t2i"] == "prompt_rewriter-pe-t2i-w4a8"


def test_components_declare_valid_memory_and_models_derive_ordered_plans() -> None:
    for component_id, spec in manifest.COMPONENTS.items():
        if spec["kind"] in manifest.UNIT_DEMANDS:
            assert declaration_problems(spec) == [], component_id
        else:
            assert "memory" not in spec and "memory_plans" not in spec

    assert manifest.COMPONENTS["transformer-2.1-int8"]["memory_plans"] == (
        "resident", "staged", "streamed",
    )
    assert manifest.COMPONENTS["vae"]["memory_plans"] == ("resident", "staged")
    assert manifest.COMPONENTS["prompt_rewriter-pe-t2i-w4a8"]["memory_plans"] == (
        "resident", "staged",
    )
    assert manifest.COMPONENTS["prompt_rewriter-pe-i2i-w4a8"]["memory"]["vision_pixels"] == (
        1024 * 1024
    )
    assert "vision_pixels" not in manifest.COMPONENTS["prompt_rewriter-pe-t2i-w4a8"]["memory"]

    for spec in manifest.SUPPORTED_MODELS:
        assert tuple(spec["memory"]) == spec["memory_plans"] == ("resident", "staged", "streamed")
        needs = [spec["memory"][level]["vram_mib"] for level in spec["memory_plans"]]
        assert needs == sorted(needs, reverse=True)
        default_components = CATALOG.select(spec["id"], {})[1]
        assert spec["memory"] == plan_requirements(
            manifest.declared_units(default_components),
            manifest.declared_units(default_components, tiled=False),
        )

    _options, base_components = CATALOG.select(manifest.DEFAULT_MODEL, {})
    _options, rewriter_components = CATALOG.select(
        manifest.DEFAULT_MODEL,
        {"prompt_enhancer": "official", "prompt_enhancer_precision": "w4a8"},
    )
    units = manifest.declared_units(rewriter_components)
    assert [unit.name for unit in units] == [
        "prompt_rewriter_t2i", "prompt_rewriter_i2i", "text_encoder", "transformer", "vae",
    ]
    plain_plan = plan_requirements(manifest.declared_units(base_components))
    rewriter_plan = plan_requirements(units)
    assert rewriter_plan["staged"]["vram_mib"] == rewriter_plan["streamed"]["vram_mib"]
    assert rewriter_plan["streamed"]["vram_mib"] > plain_plan["streamed"]["vram_mib"]


def test_provider_manifest_shape(capsys) -> None:
    assert cli.main(["manifest", "provider", "--include-supported-models"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["runtime"] == "image-generation-qwen-image"
    assert payload["provider"] == "qwen-image-2.1"
    assert payload["default_model"] == manifest.DEFAULT_MODEL
    assert payload["sampler"] == {"kind": "model", "base_default_steps": 40, "distilled_steps": 8}
    assert payload["server"]["protocol"] == "image-generation-v1"
    assert payload["features"]["supports_editing"] is True
    assert payload["features"]["max_edit_input_images"] == 10
    assert [item["id"] for item in payload["supported_models"]] == [
        "qwen-image-2.1", "qwen-image-2.1-turbo",
    ]
    turbo = payload["supported_models"][1]
    assert turbo["components"] == [
        "vae-turbo", "processor-turbo", "scheduler-turbo", "pipeline-index-turbo",
    ]
    assert turbo["component_options"]["transformer"] == {
        "parameters": ["model_precision"],
        "choices": [
            ["int8", ["transformer-2.1-turbo-int8"]],
            ["bf16", ["transformer-2.1-turbo-bf16"]],
        ],
    }
    assert turbo["component_options"]["prompt_enhancer"]["choices"][0] == ["off", None, []]
    components = {item["id"]: item for item in payload["supported_components"]}
    assert set(components) == set(manifest.COMPONENTS)
    assert components["text_encoder-heretic-nvfp4"]["quantization"] == "nvfp4"
    assert components["vae"]["size_gb"] == 1.4
    assert "parameters" not in payload

    assert cli.main(["manifest", "provider"]) == 0
    assert not (
        {"supported_models", "supported_components"} & set(json.loads(capsys.readouterr().out))
    )


def test_models_list_derives_models_from_the_downloaded_components(
    models_root: Path, materialize_component, capsys,
) -> None:
    def listed() -> tuple[dict, dict]:
        assert cli.main(["models", "list", "--validated"]) == 0
        payload = json.loads(capsys.readouterr().out)
        return (
            {item["id"]: item for item in payload["models"]},
            {item["id"]: item for item in payload["components"]},
        )

    base = CATALOG.select("qwen-image-2.1", {})[1]
    for role, component_id in base.items():
        if role != "pipeline_index":
            materialize_component(models_root, component_id)
    models, components = listed()
    assert set(models) == set(manifest.MODELS_BY_ID)
    assert set(components) == set(manifest.COMPONENTS)
    assert models["qwen-image-2.1"]["downloaded"] is False
    assert components["vae"]["downloaded"] is True
    assert components["vae"]["path"].endswith("components/vae")
    assert components["pipeline-index-2.1"]["downloaded"] is False
    assert "path" not in components["pipeline-index-2.1"]

    materialize_component(models_root, "pipeline-index-2.1")
    models, _components = listed()
    assert models["qwen-image-2.1"]["downloaded"] is True
    assert "path" not in models["qwen-image-2.1"]
    assert models["qwen-image-2.1-turbo"]["downloaded"] is False

    for component_id in (
        *manifest.MODELS_BY_ID["qwen-image-2.1-turbo"]["components"],
        "transformer-2.1-turbo-bf16",
    ):
        materialize_component(models_root, component_id)
    assert listed()[0]["qwen-image-2.1-turbo"]["downloaded"] is True

    catalog = manifest.component_catalog(models_root)
    assert catalog.model_ready("qwen-image-2.1-turbo")
    assert catalog.missing(catalog.select("qwen-image-2.1-turbo", {})[1].values()) == (
        "transformer-2.1-turbo-int8",
    )
    assert cli.main(["models", "list", "--custom"]) == 0
    assert json.loads(capsys.readouterr().out)["models"] == []


def test_models_pull_downloads_what_the_options_select_and_named_components(
    models_root: Path, materialize_component, requested: list,
) -> None:
    materialize_component(models_root, "vae")
    assert cli.main([
        "models", "pull",
        "--model", "qwen-image-2.1",
        "--model-precision", "bf16",
        "--text-encoder-precision", "bf16",
        "--component", "text_encoder-heretic-w4a8",
    ]) == 0
    base = {
        "vae",
        "transformer-2.1-bf16",
        "text_encoder-qwen3vl8b-bf16",
        "processor",
        "scheduler",
        "pipeline-index-2.1",
        "text_encoder-heretic-w4a8",
    }
    assert _downloaded(models_root) == base

    count = len(requested)
    assert cli.main(["models", "pull", "--component", "text_encoder-heretic-w4a8"]) == 0
    assert len(requested) == count

    assert cli.main([
        "models", "pull",
        "--model", "qwen-image-2.1-turbo",
        "--prompt-enhancer", "official",
    ]) == 0
    assert _downloaded(models_root) == base | {
        "transformer-2.1-turbo-int8",
        "text_encoder-qwen3vl8b-int8",
        "prompt_rewriter-pe-t2i-int8",
        "prompt_rewriter-pe-i2i-int8",
        "vae-turbo",
        "processor-turbo",
        "scheduler-turbo",
        "pipeline-index-turbo",
    }

    count = len(requested)
    assert cli.main(["models", "pull"]) == 20
    assert cli.main(["models", "pull", "--model", "nope"]) == 20
    assert cli.main(["models", "pull", "--text-encoder", "heretic"]) == 20
    assert cli.main(["models", "pull", "--model", "qwen-image-2.1-turbo", "--model-precision", "nvfp4"]) == 20
    assert cli.main(["models", "pull", "--model", "qwen-image-2.1", "--text-encoder-precision", "nvfp4"]) == 20
    assert len(requested) == count


def test_models_prefetch_downloads_the_default_options_of_the_default_model(
    models_root: Path, requested: list,
) -> None:
    assert cli.main(["models", "prefetch"]) == 0
    assert _downloaded(models_root) == set(CATALOG.select(manifest.DEFAULT_MODEL, {})[1].values())
    with pytest.raises(SystemExit) as exc:
        cli.main(["models", "prefetch", "--providers", "image-generation:nope"])
    assert exc.value.code == 2


def test_components_are_fetched_from_their_pinned_sources(
    tmp_path: Path, requested: list,
) -> None:
    catalog = manifest.component_catalog(tmp_path)
    assert catalog.pull(("transformer-2.1-turbo-int8",)) == ("transformer-2.1-turbo-int8",)
    target = catalog.directory("transformer-2.1-turbo-int8")
    assert requested == [
        (
            manifest.COMFY_REPO,
            "diffusion_models/qwen_image_2.1_turbo_int8_convrot.safetensors",
            manifest.COMFY_REVISION,
        ),
        (manifest.TURBO_REPO, "transformer/config.json", manifest.TURBO_REVISION),
    ]
    assert (target / "qwen_image_2.1_turbo_int8_convrot.safetensors").is_file()
    assert (target / "config.json").is_file()
    assert catalog.ready("transformer-2.1-turbo-int8")
    assert catalog.weight_files("transformer-2.1-turbo-int8") == (
        target / "qwen_image_2.1_turbo_int8_convrot.safetensors",
    )

    requested.clear()
    catalog.pull(("text_encoder-heretic-nvfp4",))
    assert requested == [
        (
            manifest.HERETIC_NVFP4_REPO,
            "qwen3vl_8b_nvfp4_heretic.safetensors",
            manifest.HERETIC_NVFP4_REVISION,
        ),
        (manifest.HERETIC_REPO, "config.json", manifest.HERETIC_REVISION),
        (manifest.HERETIC_REPO, "generation_config.json", manifest.HERETIC_REVISION),
        (manifest.HERETIC_REPO, "LICENSE", manifest.HERETIC_REVISION),
        (manifest.HERETIC_REPO, "NOTICE", manifest.HERETIC_REVISION),
    ]


def test_management_commands_run_in_subprocess(tmp_path: Path) -> None:
    result = subprocess.run(
        [sys.executable, "-m", "modoforge_image_generation_qwen_image_runtime", "loras", "list"],
        check=False,
        capture_output=True,
        text=True,
        env=_subprocess_env(tmp_path),
    )
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)["loras"] == []
    assert (tmp_path / "image_generation_qwen_image" / "loras").is_dir()

"""CLI, manifest, and component catalogue tests for modoforge-image-generation-moss-image-runtime."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import huggingface_hub
import pytest

import modoforge_image_generation_moss_image_runtime
import modoforge_image_generation_moss_image_runtime.cli as cli
import modoforge_image_generation_moss_image_runtime.manifest as manifest
import modoforge_runtime_common
from modoforge_image_generation_moss_image_runtime.runtime import RUNTIME
from modoforge_runtime_common.memory_plan import declaration_problems, plan_requirements
from modoforge_runtime_common.runtime_cli import RuntimeCLI

RUNTIME_ROOT = Path(__file__).resolve().parents[1]
CATALOG = manifest.component_catalog(Path("/models"))


def _downloaded(root: Path) -> set[str]:
    catalog = manifest.component_catalog(root)
    return {name for name in manifest.COMPONENTS if catalog.ready(name)}


def _subprocess_env(models_dir: Path) -> dict[str, str]:
    runtime_src = Path(modoforge_image_generation_moss_image_runtime.__file__).resolve().parents[1]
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
            "import sys; import modoforge_image_generation_moss_image_runtime.commands.server; "
            "assert 'fastapi' not in sys.modules; assert 'uvicorn' not in sys.modules; "
            "assert 'torch' not in sys.modules; assert 'diffusers' not in sys.modules; "
            "assert 'comfy_kitchen' not in sys.modules",
        ],
        check=False,
        capture_output=True,
        text=True,
        env=_subprocess_env(tmp_path),
    )
    assert result.returncode == 0, result.stderr


def test_runtime_identity_and_cli_parsing() -> None:
    assert RUNTIME.name == "image-generation-moss-image"
    assert RUNTIME.models_root.name == "image_generation_moss_image"
    assert RUNTIME.provider_identities() == (("image-generation", "moss-image"),)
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
    assert server_args.prompt_enhancer == "off"
    assert {getattr(server_args, key) for key in manifest.COMPONENT_OPTION_KEYS} == {None}

    generate_args = parser.parse_args([
        "generate", "--prompt", "p", "--output", "/tmp/o.png",
        "--lora", "nsfw-uncensored:0.8",
        "--aspect-ratio", "16:9",
        "--uncond-skip-layers", "none",
        "--slg-layers", "24",
        "--slg-scale", "3",
        "--model", "moss-image-base",
        "--model-precision", "bf16",
        "--text-encoder", "heretic",
        "--text-encoder-precision", "bf16",
    ])
    assert generate_args.lora == ["nsfw-uncensored:0.8"]
    assert generate_args.aspect_ratio == "16:9"
    assert generate_args.uncond_skip_layers == "none"
    assert generate_args.slg_scale == 3.0
    assert generate_args.num_inference_steps is None
    assert generate_args.guidance_scale is None
    assert (
        generate_args.model_precision,
        generate_args.text_encoder,
        generate_args.text_encoder_precision,
    ) == ("bf16", "heretic", "bf16")

    layout_args = parser.parse_args(["generate", "--layout", "/tmp/l.json", "--output", "/tmp/o.png"])
    assert layout_args.prompt is None and layout_args.layout == "/tmp/l.json"

    for bad_argv in (
        ["generate", "--prompt", "p"],
        ["generate", "--prompt", "p", "--output", "/tmp/o.png", "--resolution-tier", "3M"],
        ["generate", "--prompt", "p", "--output", "/tmp/o.png", "--model", "moss-image-pro"],
        ["generate", "--prompt", "p", "--output", "/tmp/o.png", "--model-precision", "w4a8"],
        ["models", "build-bundle"],
    ):
        with pytest.raises(SystemExit) as exc:
            parser.parse_args(bad_argv)
        assert exc.value.code == 2


def test_manifest_models_and_component_options_are_consistent() -> None:
    assert manifest.SUPPORTED_MODEL_IDS == ("moss-image-base", "moss-image-sft")
    assert manifest.DEFAULT_MODEL == "moss-image-sft"
    assert manifest.COMPONENT_OPTION_KEYS == (
        "model_precision", "text_encoder", "text_encoder_precision",
    )
    selectable: set[str] = set()
    for spec in manifest.SUPPORTED_MODELS:
        assert spec["components"] == manifest.SHARED_COMPONENTS
        assert spec["distilled"] is False and spec["status"] == "implemented"
        assert spec["commercial_use"] is True and spec["download_gb"] > 0
        assert "lora_capable" not in spec
        slots = spec["component_options"]
        assert tuple(slots) == ("transformer", "text_encoder")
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
        selectable.update(
            name for slot in slots.values() for row in slot["choices"] for name in row[-1]
        )

    fixed = set(manifest.SHARED_COMPONENTS)
    assert selectable | fixed == set(manifest.COMPONENTS) and not (selectable & fixed)
    assert {manifest.COMPONENTS[name]["kind"] for name in selectable} == {
        "transformer", "text_encoder",
    }
    assert [item["id"] for item in manifest.SUPPORTED_COMPONENTS] == list(manifest.COMPONENTS)
    assert [row[1] for row in manifest.TEXT_ENCODER_CHOICES if row[0] == "official"] == [
        "int8", "bf16", "w4a8",
    ]
    assert [row[1] for row in manifest.TEXT_ENCODER_CHOICES if row[0] == "heretic"] == [
        "int8", "bf16",
    ]
    assert manifest.COMPONENTS["transformer-base-int8"]["quantization"] == "int8_convrot"
    assert manifest.COMPONENTS["text_encoder-qwen3.5-9b-w4a8"]["quantization"] == "w4a8_gptq"
    assert "quantization" not in manifest.COMPONENTS["transformer-sft-bf16"]
    assert all(spec["license"] for spec in manifest.COMPONENTS.values())

    for component_id, spec in manifest.COMPONENTS.items():
        assert spec["sources"] and all(
            item["revision"] and item["files"] for item in spec["sources"]
        )
        files = CATALOG.files(component_id)
        assert len(files) == len(set(files))
        assert bool(CATALOG.weight_files(component_id)) == (
            spec["format"] != manifest.FORMAT_DIFFUSERS
        )
        if spec["format"] != manifest.FORMAT_DIFFUSERS:
            assert "config.json" in files
        assert (spec["format"] == manifest.FORMAT_COMFY) == ("quantization" in spec)

    assert manifest.LORAS[0].id == "nsfw-uncensored"
    assert "adult" in manifest.LORAS[0].tags
    assert manifest.LORAS[0].source.sha256 and manifest.LORAS[0].source.size == 74377208


@pytest.mark.parametrize("workflow", ["base", "sft"])
@pytest.mark.parametrize(("options", "model_precision", "text_encoder"), [
    ({}, "int8", "text_encoder-qwen3.5-9b-int8"),
    (
        {"model_precision": "bf16", "text_encoder_precision": "bf16"},
        "bf16",
        "text_encoder-qwen3.5-9b-bf16",
    ),
    ({"text_encoder_precision": "w4a8"}, "int8", "text_encoder-qwen3.5-9b-w4a8"),
    (
        {"model_precision": "bf16", "text_encoder": "heretic", "text_encoder_precision": "bf16"},
        "bf16",
        "text_encoder-heretic-bf16",
    ),
    ({"text_encoder": "heretic"}, "int8", "text_encoder-heretic-int8"),
    ({"model_precision": "bf16"}, "bf16", "text_encoder-qwen3.5-9b-int8"),
])
def test_component_options_select_the_components_by_role(
    workflow: str, options: dict, model_precision: str, text_encoder: str,
) -> None:
    completed, components = CATALOG.select(f"moss-image-{workflow}", options)
    assert components == {
        "transformer": f"transformer-{workflow}-{model_precision}",
        "text_encoder": text_encoder,
        "tokenizer": "tokenizer",
        "vae": "vae",
        "scheduler": "scheduler",
    }
    assert completed == {
        "model_precision": model_precision,
        "text_encoder": manifest.COMPONENTS[text_encoder]["variant"],
        "text_encoder_precision": manifest.COMPONENTS[text_encoder]["precision"],
    }


def test_components_declare_valid_memory_and_models_derive_ordered_plans() -> None:
    for component_id, spec in manifest.COMPONENTS.items():
        if spec["kind"] in manifest.UNIT_DEMANDS:
            assert declaration_problems(spec) == [], component_id
        else:
            assert "memory" not in spec and "memory_plans" not in spec
        assert ("roles" in spec) == (spec["kind"] == "text_encoder")

    encoder = manifest.COMPONENTS["text_encoder-qwen3.5-9b-int8"]
    generator = manifest.text_encoder_declaration("text_encoder-qwen3.5-9b-int8", "on")
    assert manifest.text_encoder_declaration("text_encoder-qwen3.5-9b-int8", "off") is encoder
    assert declaration_problems(generator) == []
    assert encoder["memory_plans"] == ("resident", "staged", "streamed")
    assert generator["memory_plans"] == ("resident", "staged")
    assert generator["memory"]["trunk_mib"] > encoder["memory"]["trunk_mib"]
    assert generator["memory"]["stack_mib"] == encoder["memory"]["stack_mib"]
    assert manifest.COMPONENTS["vae"]["memory_plans"] == ("resident", "staged")

    for spec in manifest.SUPPORTED_MODELS:
        assert tuple(spec["memory"]) == spec["memory_plans"] == ("resident", "staged", "streamed")
        needs = [spec["memory"][level]["vram_mib"] for level in spec["memory_plans"]]
        assert needs == sorted(needs, reverse=True)
        assert "min_vram_gb" not in spec
        default_components = CATALOG.select(spec["id"], {})[1]
        assert spec["memory"] == plan_requirements(
            manifest.declared_units(default_components),
            manifest.declared_units(default_components, tiled=False),
        )

    _options, components = CATALOG.select(manifest.DEFAULT_MODEL, {})
    plain = plan_requirements(manifest.declared_units(components, "off"))
    enhanced = plan_requirements(manifest.declared_units(components, "on"))
    assert enhanced["staged"]["vram_mib"] == enhanced["streamed"]["vram_mib"]
    assert enhanced["streamed"]["vram_mib"] > plain["streamed"]["vram_mib"]


def test_provider_manifest_shape(capsys) -> None:
    assert cli.main(["manifest", "provider", "--include-supported-models"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["runtime"] == "image-generation-moss-image"
    assert payload["provider"] == "moss-image"
    assert payload["default_model"] == manifest.DEFAULT_MODEL
    assert payload["sampler"]["default_steps"] == 50
    assert payload["sampler"]["default_uncond_skip_layers"] == [22]
    assert payload["server"]["protocol"] == "image-generation-v1"
    assert payload["features"]["supports_editing"] is False
    assert payload["features"]["supports_layout_prompt"] is True
    assert payload["features"]["supports_prompt_enhancer"] is True
    assert payload["sampler"]["prompt_enhancer"] == "selected text encoder"
    assert [item["id"] for item in payload["supported_models"]] == [
        "moss-image-base", "moss-image-sft",
    ]
    sft = payload["supported_models"][1]
    assert sft["components"] == ["tokenizer", "vae", "scheduler"]
    assert sft["component_options"]["transformer"] == {
        "parameters": ["model_precision"],
        "choices": [["int8", ["transformer-sft-int8"]], ["bf16", ["transformer-sft-bf16"]]],
    }
    assert sft["component_options"]["text_encoder"]["parameters"] == [
        "text_encoder", "text_encoder_precision",
    ]
    assert sft["component_options"]["text_encoder"]["choices"][-1] == [
        "heretic", "bf16", ["text_encoder-heretic-bf16"],
    ]
    components = {item["id"]: item for item in payload["supported_components"]}
    assert set(components) == set(manifest.COMPONENTS)
    assert components["text_encoder-qwen3.5-9b-w4a8"]["quantization"] == "w4a8_gptq"
    assert components["text_encoder-heretic-int8"]["variant"] == "heretic"
    assert "parameters" not in payload

    assert cli.main(["manifest", "provider"]) == 0
    assert not (
        {"supported_models", "supported_components"} & set(json.loads(capsys.readouterr().out))
    )
    rendered = RUNTIME_ROOT / "manifests"
    assert sorted(path.name for path in rendered.iterdir()) == ["image-generation-moss-image.json"]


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

    sft = CATALOG.select("moss-image-sft", {})[1]
    for role, component_id in sft.items():
        if role != "scheduler":
            materialize_component(models_root, component_id)
    models, components = listed()
    assert set(models) == set(manifest.MODELS_BY_ID)
    assert set(components) == set(manifest.COMPONENTS)
    assert models["moss-image-sft"]["downloaded"] is False
    assert components["vae"]["downloaded"] is True
    assert components["vae"]["path"].endswith("components/vae")
    assert components["scheduler"]["downloaded"] is False
    assert "path" not in components["scheduler"]

    materialize_component(models_root, "scheduler")
    models, _components = listed()
    assert models["moss-image-sft"]["downloaded"] is True
    assert "path" not in models["moss-image-sft"]
    assert models["moss-image-base"]["downloaded"] is False

    materialize_component(models_root, "transformer-base-bf16")
    assert listed()[0]["moss-image-base"]["downloaded"] is True
    catalog = manifest.component_catalog(models_root)
    assert catalog.model_ready("moss-image-base")
    assert catalog.missing(catalog.select("moss-image-base", {})[1].values()) == (
        "transformer-base-int8",
    )
    assert cli.main(["models", "list", "--custom"]) == 0
    assert json.loads(capsys.readouterr().out)["models"] == []


def test_models_pull_downloads_what_the_options_select_and_named_components(
    models_root: Path, materialize_component, requested: list,
) -> None:
    materialize_component(models_root, "vae")
    assert cli.main([
        "models", "pull",
        "--model", "moss-image-base",
        "--text-encoder-precision", "w4a8",
        "--component", "text_encoder-heretic-int8",
    ]) == 0
    base = {
        "vae",
        "transformer-base-int8",
        "text_encoder-qwen3.5-9b-w4a8",
        "tokenizer",
        "scheduler",
        "text_encoder-heretic-int8",
    }
    assert _downloaded(models_root) == base

    count = len(requested)
    assert cli.main([
        "models", "pull", "--model", "moss-image-base", "--text-encoder-precision", "w4a8",
    ]) == 0
    assert cli.main(["models", "pull", "--component", "text_encoder-heretic-int8"]) == 0
    assert len(requested) == count

    assert cli.main([
        "models", "pull",
        "--model", "moss-image-sft",
        "--model-precision", "bf16",
        "--text-encoder", "heretic",
    ]) == 0
    assert _downloaded(models_root) == base | {"transformer-sft-bf16"}

    count = len(requested)
    assert cli.main(["models", "pull"]) == 20
    assert cli.main(["models", "pull", "--model", "nope"]) == 20
    assert cli.main(["models", "pull", "--text-encoder", "heretic"]) == 20
    assert cli.main([
        "models", "pull",
        "--model", "moss-image-sft",
        "--text-encoder", "heretic",
        "--text-encoder-precision", "w4a8",
    ]) == 20
    assert len(requested) == count


def test_models_prefetch_downloads_the_default_options_of_the_default_model(
    models_root: Path, requested: list,
) -> None:
    assert cli.main(["models", "prefetch"]) == 0
    assert _downloaded(models_root) == {
        "transformer-sft-int8", "text_encoder-qwen3.5-9b-int8", "tokenizer", "vae", "scheduler",
    }
    with pytest.raises(SystemExit) as exc:
        cli.main(["models", "prefetch", "--providers", "image-generation:nope"])
    assert exc.value.code == 2


def test_components_are_fetched_from_their_pinned_sources(
    tmp_path: Path, requested: list,
) -> None:
    catalog = manifest.component_catalog(tmp_path)
    assert catalog.pull(("transformer-sft-int8",)) == ("transformer-sft-int8",)
    target = catalog.directory("transformer-sft-int8")
    assert requested == [
        (
            manifest.COMFY_REPO,
            "diffusion_models/moss_image_sft_int8_convrot.safetensors",
            manifest.COMFY_REVISION,
        ),
        (manifest.SFT_REPO, "transformer/config.json", manifest.SFT_REVISION),
    ]
    assert (target / "moss_image_sft_int8_convrot.safetensors").is_file()
    assert (target / "config.json").is_file()
    assert catalog.ready("transformer-sft-int8")
    assert catalog.weight_files("transformer-sft-int8") == (
        target / "moss_image_sft_int8_convrot.safetensors",
    )
    for component_id in (*manifest.SHARED_COMPONENTS, "text_encoder-qwen3.5-9b-int8"):
        official = [
            item for item in manifest.COMPONENTS[component_id]["sources"]
            if item["repo"] != manifest.COMFY_REPO
        ]
        assert official and all(item["repo"] == manifest.BASE_REPO for item in official)
    assert manifest.LICENSE_SOURCE.startswith(f"https://huggingface.co/{manifest.BASE_REPO}/")

    requested.clear()
    catalog.pull(("text_encoder-heretic-int8",))
    assert requested[0] == (
        manifest.HERETIC_REPO,
        "int8/moss_te_heretic_full_int8_convrot.safetensors",
        manifest.HERETIC_REVISION,
    )
    assert requested[1] == (manifest.HERETIC_REPO, "config.json", manifest.HERETIC_REVISION)


def test_management_commands_run_in_subprocess(tmp_path: Path) -> None:
    result = subprocess.run(
        [sys.executable, "-m", "modoforge_image_generation_moss_image_runtime", "loras", "list"],
        check=False,
        capture_output=True,
        text=True,
        env=_subprocess_env(tmp_path),
    )
    assert result.returncode == 0, result.stderr
    loras = json.loads(result.stdout)["loras"]
    assert [item["id"] for item in loras] == ["nsfw-uncensored"]
    assert loras[0]["downloaded"] is False and loras[0]["status"] == "builtin"
    assert (tmp_path / "image_generation_moss_image" / "loras").is_dir()

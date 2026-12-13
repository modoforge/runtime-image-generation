"""CLI, manifest, and component catalogue tests for modoforge-image-generation-minimax-h3-runtime."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import huggingface_hub
import pytest

import modoforge_image_generation_minimax_h3_runtime
import modoforge_image_generation_minimax_h3_runtime.cli as cli
import modoforge_image_generation_minimax_h3_runtime.manifest as manifest
import modoforge_runtime_common
from modoforge_image_generation_minimax_h3_runtime.runtime import RUNTIME
from modoforge_runtime_common.memory_plan import declaration_problems, plan_requirements
from modoforge_runtime_common.runtime_cli import RuntimeCLI

SERVER_ARGS = [
    "server", "run",
    "--state-file", "/tmp/s.json",
    "--parent-pid", "0",
    "--transport", "tcp",
]
CATALOG = manifest.component_catalog(Path("/models/image_generation_minimax_h3"))


def _downloaded(root: Path) -> set[str]:
    catalog = manifest.component_catalog(root)
    return {name for name in manifest.COMPONENTS if catalog.ready(name)}


def _subprocess_env(models_dir: Path) -> dict[str, str]:
    runtime_src = Path(modoforge_image_generation_minimax_h3_runtime.__file__).resolve().parents[1]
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
            "import sys; import modoforge_image_generation_minimax_h3_runtime.commands.server; "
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
    assert RUNTIME.name == "image-generation-minimax-h3"
    assert RUNTIME.models_root.name == "image_generation_minimax_h3"
    assert RUNTIME.provider_identities() == (("image-generation", "minimax-h3-image"),)
    assert isinstance(cli.build_cli(), RuntimeCLI)

    parser = cli.build_cli().parser
    server_args = parser.parse_args(SERVER_ARGS)
    assert (server_args.command, server_args.server_command) == ("server", "run")
    assert server_args.model == manifest.DEFAULT_MODEL
    assert server_args.memory_plan == "auto"
    assert {getattr(server_args, key) for key in manifest.COMPONENT_OPTION_KEYS} == {None}
    assert parser.parse_args([*SERVER_ARGS, "--memory-plan", "streamed", "--lora", "a:0.5"]).lora == [
        "a:0.5",
    ]

    generate_args = parser.parse_args([
        "generate", "--prompt", "p", "--output", "/tmp/o.png",
        "--lora", "style:0.8",
        "--reference", "/tmp/a.png",
        "--reference", "/tmp/b.png",
        "--aspect-ratio", "21:9",
        "--resolution-tier", "4K",
        "--model-precision", "int8",
        "--text-encoder-precision", "nvfp4",
    ])
    assert generate_args.lora == ["style:0.8"]
    assert generate_args.reference == ["/tmp/a.png", "/tmp/b.png"]
    assert (generate_args.aspect_ratio, generate_args.resolution_tier) == ("21:9", "4K")
    assert generate_args.height is None and generate_args.seed is None
    assert generate_args.model == manifest.DEFAULT_MODEL
    assert (generate_args.model_precision, generate_args.text_encoder_precision) == (
        "int8", "nvfp4",
    )

    for bad_argv in (
        [*SERVER_ARGS, "--prompt", "p"],
        ["generate", "--output", "/tmp/o.png"],
        ["generate", "--prompt", "p", "--output", "/tmp/o.png", "--resolution-tier", "1K"],
        ["generate", "--prompt", "p", "--output", "/tmp/o.png", "--model", "minimax-h3-image-fp8"],
        ["generate", "--prompt", "p", "--output", "/tmp/o.png", "--model-precision", "nvfp4"],
        ["generate", "--prompt", "p", "--output", "/tmp/o.png", "--negative-prompt", "1"],
        ["generate", "--prompt", "p", "--output", "/tmp/o.png", "--num-inference-steps", "1"],
        ["generate", "--prompt", "p", "--output", "/tmp/o.png", "--true-cfg-scale", "1"],
    ):
        with pytest.raises(SystemExit) as exc:
            parser.parse_args(bad_argv)
        assert exc.value.code == 2


def test_manifest_models_and_component_options_are_consistent() -> None:
    assert manifest.SUPPORTED_MODEL_IDS == ("minimax-h3-image", "minimax-h3-image-pruned")
    assert manifest.DEFAULT_MODEL == "minimax-h3-image-pruned"
    assert manifest.COMPONENT_OPTION_KEYS == ("model_precision", "text_encoder_precision")
    selectable: set[str] = set()
    for spec in manifest.SUPPORTED_MODELS:
        assert spec["components"] == manifest.SHARED_COMPONENTS
        assert spec["status"] == "implemented" and spec["distilled"] is True
        assert spec["default_steps"] == 6
        assert (spec["adaln_curve"] == {"rank": 8, "grid": 1025}) == spec["pruned"] == (
            "pruned" in spec["id"]
        )
        assert spec["download_gb"] > 0
        assert spec["commercial_use"] is True and len(spec["commercial_use_conditions"]) == 3
        assert spec["max_reference_images"] == 16 and spec["canvas_multiple"] == 32
        slots = spec["component_options"]
        assert tuple(slots) == ("transformer", "text_encoder")
        for precision, (transformer,) in slots["transformer"]["choices"]:
            facts = manifest.COMPONENTS[transformer]
            assert (facts["kind"], facts["pruned"], facts["precision"]) == (
                "transformer", spec["pruned"], precision,
            )
            assert (facts["format"] == manifest.FORMAT_COMFY) == spec["pruned"]
        for precision, (text_encoder,) in slots["text_encoder"]["choices"]:
            facts = manifest.COMPONENTS[text_encoder]
            assert (facts["kind"], facts["precision"]) == ("text_encoder", precision)
        selectable.update(
            name for slot in slots.values() for row in slot["choices"] for name in row[-1]
        )

    fixed = set(manifest.SHARED_COMPONENTS)
    assert selectable | fixed == set(manifest.COMPONENTS) and not (selectable & fixed)
    assert [item["id"] for item in manifest.SUPPORTED_COMPONENTS] == list(manifest.COMPONENTS)
    assert [row[0] for row in manifest.TRANSFORMER_CHOICES[False]] == ["bf16"]
    assert [row[0] for row in manifest.TRANSFORMER_CHOICES[True]] == ["w4a8", "int8", "bf16"]
    assert [row[0] for row in manifest.TEXT_ENCODER_CHOICES[False]] == ["bf16", "int8", "nvfp4"]
    assert [row[0] for row in manifest.TEXT_ENCODER_CHOICES[True]] == ["int8", "bf16", "nvfp4"]
    assert {
        name: spec["quantization"]
        for name, spec in manifest.COMPONENTS.items()
        if "quantization" in spec
    } == {
        "transformer-comfy-int8": "int8_convrot",
        "transformer-comfy-w4a8": "w4a8",
        "text_encoder-comfy-int8": "int8_convrot",
        "text_encoder-comfy-nvfp4": "nvfp4_awq",
    }
    for component_id, spec in manifest.COMPONENTS.items():
        assert spec["sources"] and all(
            item["revision"] and item["files"] for item in spec["sources"]
        )
        assert spec["license"] in (manifest.BASE_LICENSE, manifest.CONDITIONER_LICENSE)
        if spec["format"] == manifest.FORMAT_COMFY:
            files = CATALOG.files(component_id)
            assert len(files) == 1 and files[0].endswith(".safetensors")
            assert CATALOG.weight_files(component_id) == (CATALOG.directory(component_id) / files[0],)

    for component_id, count in (("transformer-bf16", 12), ("text_encoder-bf16", 14)):
        shards = CATALOG.weight_files(component_id)
        assert len(shards) == count
        assert [path.name for path in shards] == sorted(path.name for path in shards)


@pytest.mark.parametrize(("model", "options", "transformer", "text_encoder"), [
    ("minimax-h3-image", {}, "transformer-bf16", "text_encoder-bf16"),
    (
        "minimax-h3-image",
        {"text_encoder_precision": "int8"},
        "transformer-bf16",
        "text_encoder-comfy-int8",
    ),
    ("minimax-h3-image-pruned", {}, "transformer-comfy-w4a8", "text_encoder-comfy-int8"),
    (
        "minimax-h3-image-pruned",
        {"model_precision": "bf16", "text_encoder_precision": "bf16"},
        "transformer-comfy-bf16",
        "text_encoder-bf16",
    ),
    (
        "minimax-h3-image-pruned",
        {"model_precision": "int8"},
        "transformer-comfy-int8",
        "text_encoder-comfy-int8",
    ),
    (
        "minimax-h3-image-pruned",
        {"text_encoder_precision": "nvfp4"},
        "transformer-comfy-w4a8",
        "text_encoder-comfy-nvfp4",
    ),
    (
        "minimax-h3-image-pruned",
        {"model_precision": "int8", "text_encoder_precision": "nvfp4"},
        "transformer-comfy-int8",
        "text_encoder-comfy-nvfp4",
    ),
])
def test_component_options_select_the_components_by_role(
    model: str, options: dict, transformer: str, text_encoder: str,
) -> None:
    completed, components = CATALOG.select(model, options)
    assert components == {
        "transformer": transformer,
        "text_encoder": text_encoder,
        "vae": "vae",
        "tokenizer": "tokenizer",
        "processor": "processor",
        "scheduler": "scheduler",
        "pipeline_index": "pipeline-index",
        "text_encoder_config": "text_encoder-config",
    }
    assert completed == {
        "model_precision": manifest.COMPONENTS[transformer]["precision"],
        "text_encoder_precision": manifest.COMPONENTS[text_encoder]["precision"],
    }


def test_conditioner_components_use_the_video_runtime_pins() -> None:
    assert manifest.VIDEO_RUNTIME_DOMAIN == "video_generation_minimax_h3"
    assert (manifest.CONDITIONER_REPO, manifest.CONDITIONER_REVISION) == (
        "MiniMaxAI/MiniMax-H3", "42ed227ee7df40d41602854ae760620d6eb651fe",
    )
    assert (manifest.COMFY_CONDITIONER_REPO, manifest.COMFY_CONDITIONER_REVISION) == (
        "Comfy-Org/MiniMax-H3", "54472221d27c695fca9621b0c3ed52f06c4af707",
    )
    conditioner_repos = {manifest.CONDITIONER_REPO, manifest.COMFY_CONDITIONER_REPO}
    for component_id, spec in manifest.COMPONENTS.items():
        shared = {item["repo"] for item in spec["sources"]} <= conditioner_repos
        assert shared == (component_id in manifest.VIDEO_RUNTIME_COMPONENTS), component_id
        assert (spec["license"] == manifest.CONDITIONER_LICENSE) == shared
    assert CATALOG.linked_roots == dict.fromkeys(
        manifest.VIDEO_RUNTIME_COMPONENTS, Path("/models/video_generation_minimax_h3"),
    )
    assert CATALOG.files("text_encoder-comfy-int8") == (
        "qwen3vl_32b_minimax_h3_int8_convrot.safetensors",
    )
    assert CATALOG.files("text_encoder-comfy-nvfp4") == (
        "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors",
    )
    assert CATALOG.files("text_encoder-config") == ("config.json",)


def test_components_declare_valid_memory_and_models_derive_ordered_plans() -> None:
    for component_id, spec in manifest.COMPONENTS.items():
        if spec["kind"] in manifest.UNIT_DEMANDS:
            assert declaration_problems(spec) == [], component_id
        else:
            assert "memory" not in spec and "memory_plans" not in spec

    assert manifest.COMPONENTS["transformer-comfy-w4a8"]["memory_plans"] == (
        "resident", "staged", "streamed",
    )
    assert manifest.COMPONENTS["text_encoder-comfy-int8"]["memory_plans"] == (
        "resident", "staged", "streamed",
    )
    assert manifest.COMPONENTS["vae"]["memory_plans"] == ("resident", "staged")

    for spec in manifest.SUPPORTED_MODELS:
        assert tuple(spec["memory"]) == spec["memory_plans"] == ("resident", "staged", "streamed")
        needs = [spec["memory"][level]["vram_mib"] for level in spec["memory_plans"]]
        assert needs == sorted(needs, reverse=True)
        default_components = CATALOG.select(spec["id"], {})[1]
        assert spec["memory"] == plan_requirements(manifest.declared_units(default_components))

    assert (
        manifest.MODELS_BY_ID["minimax-h3-image-pruned"]["download_gb"]
        < manifest.MODELS_BY_ID["minimax-h3-image"]["download_gb"]
    )


def test_request_activations_follow_the_canvas_and_its_references() -> None:
    megabyte, megapixel = 1024 * 1024, 1024 * 1024
    _options, components = CATALOG.select(manifest.DEFAULT_MODEL, {})
    transformer = manifest.COMPONENTS[components["transformer"]]["memory"]
    encoder = manifest.COMPONENTS[components["text_encoder"]]["memory"]
    vae = manifest.COMPONENTS[components["vae"]]["memory"]

    base = manifest.request_activations(components, pixels=4 * megapixel)
    assert base == {
        "text_encoder": encoder["activation_mib"] * megabyte,
        "transformer": (
            transformer["activation_mib"] * megabyte
            + transformer["activation_per_pixel"] * 4 * megapixel
        ),
        "vae": vae["activation_mib"] * megabyte + vae["activation_per_pixel"] * 4 * megapixel,
    }
    edit = manifest.request_activations(
        components,
        pixels=4 * megapixel,
        reference_pixels=(megapixel, 6 * megapixel),
        vision_pixels=(megapixel, megapixel),
    )
    assert edit == {
        "text_encoder": (
            encoder["activation_mib"] * megabyte + encoder["vision_per_pixel"] * 2 * megapixel
        ),
        "transformer": (
            transformer["activation_mib"] * megabyte
            + transformer["activation_per_pixel"] * 11 * megapixel
        ),
        "vae": vae["activation_mib"] * megabyte + vae["reference_per_pixel"] * 6 * megapixel,
    }
    small = manifest.request_activations(
        components,
        pixels=4 * megapixel,
        reference_pixels=(megapixel,),
        vision_pixels=(megapixel,),
    )
    assert small["vae"] == base["vae"]


def test_provider_manifest_shape(capsys) -> None:
    assert cli.main(["manifest", "provider", "--include-supported-models"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["runtime"] == "image-generation-minimax-h3"
    assert (payload["kind"], payload["provider"]) == ("image-generation", "minimax-h3-image")
    assert payload["default_model"] == manifest.DEFAULT_MODEL
    assert payload["sampler"] == {"kind": "distilled", "steps": 6}
    assert payload["server"]["protocol"] == "image-generation-v1"
    features = payload["features"]
    assert features["supports_editing"] is True and features["max_edit_input_images"] == 16
    assert features["supports_negative_prompt"] is False
    assert features["supports_inference_steps"] is False
    assert features["supported_resolution_tiers"] == ["2K", "4K"]
    assert [item["id"] for item in payload["supported_models"]] == [
        "minimax-h3-image", "minimax-h3-image-pruned",
    ]
    official, pruned = payload["supported_models"]
    assert official["pruned"] is False and official["adaln_curve"] is None
    assert pruned["adaln_curve"] == {"rank": 8, "grid": 1025}
    assert pruned["components"] == [
        "vae", "tokenizer", "processor", "scheduler", "pipeline-index", "text_encoder-config",
    ]
    assert official["component_options"]["transformer"] == {
        "parameters": ["model_precision"],
        "choices": [["bf16", ["transformer-bf16"]]],
    }
    assert pruned["component_options"]["text_encoder"] == {
        "parameters": ["text_encoder_precision"],
        "choices": [
            ["int8", ["text_encoder-comfy-int8"]],
            ["bf16", ["text_encoder-bf16"]],
            ["nvfp4", ["text_encoder-comfy-nvfp4"]],
        ],
    }
    components = {item["id"]: item for item in payload["supported_components"]}
    assert set(components) == set(manifest.COMPONENTS)
    assert components["transformer-comfy-w4a8"]["pruned"] is True
    assert components["transformer-bf16"]["size_gb"] == 66.3
    assert components["text_encoder-comfy-nvfp4"]["quantization"] == "nvfp4_awq"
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

    catalog = manifest.component_catalog(models_root)
    for role, component_id in catalog.select("minimax-h3-image-pruned", {})[1].items():
        if role != "text_encoder_config":
            materialize_component(models_root, component_id)
    models, components = listed()
    assert set(models) == set(manifest.MODELS_BY_ID)
    assert set(components) == set(manifest.COMPONENTS)
    assert models["minimax-h3-image-pruned"]["downloaded"] is False
    assert components["vae"]["downloaded"] is True
    assert components["vae"]["path"].endswith("components/vae")
    assert components["text_encoder-config"]["downloaded"] is False
    assert "path" not in components["text_encoder-config"]

    materialize_component(models_root, "text_encoder-config")
    models, _components = listed()
    assert models["minimax-h3-image-pruned"]["downloaded"] is True
    assert "path" not in models["minimax-h3-image-pruned"]
    assert models["minimax-h3-image"]["downloaded"] is False
    assert catalog.missing(
        catalog.select("minimax-h3-image", {"text_encoder_precision": "int8"})[1].values(),
    ) == ("transformer-bf16",)

    materialize_component(models_root, "transformer-bf16")
    assert listed()[0]["minimax-h3-image"]["downloaded"] is True
    assert catalog.model_ready("minimax-h3-image")
    assert catalog.missing(catalog.select("minimax-h3-image", {})[1].values()) == (
        "text_encoder-bf16",
    )
    assert cli.main(["models", "list", "--custom"]) == 0
    assert json.loads(capsys.readouterr().out)["models"] == []


def test_models_pull_and_prefetch_download_what_the_options_select(
    models_root: Path, materialize_component, requested: list,
) -> None:
    materialize_component(models_root, "vae")
    assert cli.main([
        "models", "pull",
        "--model", "minimax-h3-image-pruned",
        "--model-precision", "int8",
        "--component", "text_encoder-comfy-nvfp4",
    ]) == 0
    pulled = {
        "vae",
        "transformer-comfy-int8",
        "text_encoder-comfy-int8",
        "tokenizer",
        "processor",
        "scheduler",
        "pipeline-index",
        "text_encoder-config",
        "text_encoder-comfy-nvfp4",
    }
    assert _downloaded(models_root) == pulled

    count = len(requested)
    assert cli.main([
        "models", "pull", "--model", "minimax-h3-image-pruned", "--model-precision", "int8",
    ]) == 0
    assert cli.main(["models", "pull", "--component", "text_encoder-comfy-nvfp4"]) == 0
    assert len(requested) == count

    assert cli.main(["models", "prefetch"]) == 0
    assert _downloaded(models_root) == pulled | {"transformer-comfy-w4a8"}
    assert len(requested) == count + 1

    assert cli.main(["models", "pull"]) == 20
    assert cli.main(["models", "pull", "--model", "nope"]) == 20
    assert cli.main(["models", "pull", "--text-encoder-precision", "nvfp4"]) == 20
    assert cli.main(["models", "pull", "--model", "minimax-h3-image", "--model-precision", "int8"]) == 20
    with pytest.raises(SystemExit) as exc:
        cli.main(["models", "prefetch", "--model", "nope"])
    assert exc.value.code == 2
    assert len(requested) == count + 1


def test_components_are_fetched_from_their_pinned_sources(
    tmp_path: Path, requested: list,
) -> None:
    catalog = manifest.component_catalog(tmp_path / "image_generation_minimax_h3")
    assert catalog.pull(("transformer-comfy-w4a8",)) == ("transformer-comfy-w4a8",)
    assert requested == [
        (
            manifest.COMFY_REPO,
            "diffusion_models/minimax_h3_image_pruned_w4a8.safetensors",
            manifest.COMFY_REVISION,
        ),
    ]
    assert catalog.ready("transformer-comfy-w4a8")
    assert catalog.weight_files("transformer-comfy-w4a8") == (
        catalog.directory("transformer-comfy-w4a8") / "minimax_h3_image_pruned_w4a8.safetensors",
    )

    requested.clear()
    catalog.pull(("vae", "pipeline-index", "text_encoder-comfy-nvfp4"))
    assert requested == [
        (manifest.BASE_REPO, "vae_diffusers/config.json", manifest.BASE_REVISION),
        (
            manifest.BASE_REPO,
            "vae_diffusers/diffusion_pytorch_model.safetensors",
            manifest.BASE_REVISION,
        ),
        (manifest.BASE_REPO, "modular_model_index.json", manifest.BASE_REVISION),
        (
            manifest.COMFY_CONDITIONER_REPO,
            "text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors",
            manifest.COMFY_CONDITIONER_REVISION,
        ),
    ]

    requested.clear()
    selected = catalog.select(
        "minimax-h3-image-pruned", {"text_encoder_precision": "nvfp4"},
    )[1].values()
    assert catalog.pull(selected) == ("tokenizer", "processor", "scheduler", "text_encoder-config")
    assert catalog.missing(selected) == ()
    assert {repo for repo, _name, _revision in requested} == {
        manifest.CONDITIONER_REPO, manifest.BASE_REPO,
    }


def test_pull_links_conditioner_files_the_video_runtime_holds(
    tmp_path: Path, requested: list,
) -> None:
    catalog = manifest.component_catalog(tmp_path / "image_generation_minimax_h3")
    held = tmp_path / "video_generation_minimax_h3" / "components"
    (held / "text_encoder-comfy-int8").mkdir(parents=True)
    (
        held / "text_encoder-comfy-int8" / "qwen3vl_32b_minimax_h3_int8_convrot.safetensors"
    ).write_bytes(b"weights")
    (held / "processor").mkdir()
    (held / "processor" / "preprocessor_config.json").write_bytes(b"{}")
    (held / "tokenizer").mkdir()
    (held / "tokenizer" / "vocab.json").write_bytes(b"")
    (held / "transformer-comfy-w4a8").mkdir()
    (
        held / "transformer-comfy-w4a8" / "minimax_h3_image_pruned_w4a8.safetensors"
    ).write_bytes(b"other")

    logged: list[str] = []
    assert catalog.pull(("text_encoder-comfy-int8",), log=logged.append) == (
        "text_encoder-comfy-int8",
    )
    linked = (
        catalog.directory("text_encoder-comfy-int8")
        / "qwen3vl_32b_minimax_h3_int8_convrot.safetensors"
    )
    assert requested == [] and linked.read_bytes() == b"weights"
    assert linked.samefile(
        held / "text_encoder-comfy-int8" / "qwen3vl_32b_minimax_h3_int8_convrot.safetensors",
    )
    assert logged == [
        "text_encoder-comfy-int8: linked qwen3vl_32b_minimax_h3_int8_convrot.safetensors "
        "from video_generation_minimax_h3",
    ]

    catalog.pull(("processor",))
    assert (catalog.directory("processor") / "preprocessor_config.json").read_bytes() == b"{}"
    assert [name for _repo, name, _revision in requested] == [
        "processor/video_preprocessor_config.json",
        "processor/chat_template.json",
        "processor/tokenizer_config.json",
        "processor/tokenizer.json",
        "processor/vocab.json",
        "processor/merges.txt",
    ]

    requested.clear()
    catalog.pull(("tokenizer",))
    assert len(requested) == 4
    assert (catalog.directory("tokenizer") / "vocab.json").read_bytes() == b"x"

    requested.clear()
    catalog.pull(("transformer-comfy-w4a8",))
    assert len(requested) == 1


def test_management_commands_run_in_subprocess(tmp_path: Path) -> None:
    result = subprocess.run(
        [sys.executable, "-m", "modoforge_image_generation_minimax_h3_runtime", "loras", "list"],
        check=False,
        capture_output=True,
        text=True,
        env=_subprocess_env(tmp_path),
    )
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)["loras"] == []
    assert (tmp_path / "image_generation_minimax_h3" / "loras").is_dir()

"""Engine, LoRA, rewriter, memory estimate, and HTTP server tests for Qwen-Image runtime."""

from __future__ import annotations

import json
import struct
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from modoforge_image_generation_qwen_image_runtime import manifest
from modoforge_image_generation_qwen_image_runtime.commands import server as server_command
from modoforge_image_generation_qwen_image_runtime.param import PARAMS
from modoforge_image_generation_qwen_image_runtime.providers import get_qwen_image_provider
from modoforge_image_generation_qwen_image_runtime.providers.canvas import (
    preset_canvas,
    resolve_canvas,
)
from modoforge_image_generation_qwen_image_runtime.providers.components import (
    QwenImageComponentStore,
    parse_rewriter_output,
)
from modoforge_image_generation_qwen_image_runtime.providers.lora import (
    LoraSelection,
    analyze_lora,
    classify_target,
)
from modoforge_image_generation_qwen_image_runtime.providers.request import (
    QwenImageGenerationRequest,
)
from modoforge_runtime_common.errors import (
    InvalidArgumentError,
    MissingDependencyError,
    ProviderExecutionError,
)
from modoforge_runtime_common.lora import LoraCatalog, LoraRecord, LoraSource
from modoforge_runtime_server_common.core.lifecycle import ServerLifecycle
from modoforge_runtime_server_common.image_generation.server import create_app
from modoforge_runtime_server_common.image_generation.service import EngineSession

STYLE = LoraRecord(
    id="my-style",
    display_name="My style",
    role="composable",
    category="style",
    workflows=("base", "turbo"),
    source=LoraSource(repo="org/repo", revision="abc", filename="style.safetensors"),
)
BASE_ONLY = LoraRecord(
    id="base-only",
    display_name="Base only",
    role="composable",
    category="style",
    workflows=("base",),
    source=LoraSource(repo="org/repo", revision="abc", filename="base.safetensors"),
)


class FakeStore:
    def __init__(self, catalog: LoraCatalog) -> None:
        self.catalog = catalog
        self.calls: list[tuple[str, object]] = []
        self.closed = 0

    def load_components(self, **kwargs) -> None:
        self.calls.append(("load_components", kwargs))

    def attach_loras(self, selections) -> None:
        self.calls.append(("loras", tuple(selections)))

    def plan_placement(self):
        self.calls.append(("plan", None))
        return {"memory_plan": "staged"}

    def warm(self) -> None:
        self.calls.append(("warm", None))

    def run(self, request):
        self.calls.append(("run", request))
        request.output.parent.mkdir(parents=True, exist_ok=True)
        request.output.write_bytes(b"png")
        return {
            "seed": request.seed if request.seed is not None else 7,
            "width": 1024,
            "height": 1024,
            "caption": None,
        }

    def close(self) -> None:
        self.closed += 1

    def calls_of(self, kind: str) -> list[object]:
        return [payload for event, payload in self.calls if event == kind]


def _write_lora(path: Path, names: tuple[str, ...]) -> None:
    header: dict[str, object] = {}
    offset = 0
    for name in names:
        header[name] = {"dtype": "BF16", "shape": [2, 2], "data_offsets": [offset, offset + 8]}
        offset += 8
    header["__metadata__"] = {"format": "pt"}
    raw = json.dumps(header).encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(struct.pack("<Q", len(raw)) + raw + b"\0" * offset)


def _catalog(
    root: Path,
    *downloaded: str,
    keys: tuple[str, ...] = (
        "transformer.transformer_blocks.0.attn.to_q.lora_A.weight",
        "transformer.transformer_blocks.0.attn.to_q.lora_B.weight",
    ),
) -> LoraCatalog:
    catalog = LoraCatalog(
        root=manifest.loras_dir(root),
        builtin=(STYLE, BASE_ONLY),
        categories=manifest.LORA_CATEGORIES,
        workflows=manifest.WORKFLOWS,
        analyze=analyze_lora,
        download=lambda record, target: None,
    )
    for lora_id in downloaded:
        record, _status = catalog.record(lora_id)
        _write_lora(catalog.file_path(record), keys)
        catalog.pull(lora_id)
    return catalog


def _engine(
    store: FakeStore, *, model: str = "qwen-image-2.1", loras=(), **component_options: str,
):
    return get_qwen_image_provider("qwen-image-2.1").create_engine(
        model=model,
        component_options=component_options,
        device="cuda:0",
        memory_plan="staged",
        attention_backend="sdpa",
        loras=loras,
        store=store,
    )


def test_canvas_presets_and_resolution() -> None:
    assert preset_canvas("16:9", "2K") == (1536, 2752)
    assert preset_canvas("9:16", "1K") == (1376, 768)
    for tier in manifest.RESOLUTION_TIERS:
        for ratio in manifest.ASPECT_RATIOS:
            height, width = preset_canvas(ratio, tier)
            assert height % 32 == 0 and width % 32 == 0
    assert resolve_canvas(
        height=None, width=None, aspect_ratio=None, resolution_tier=None, has_references=False,
    ) == ((1024, 1024), 1024)
    assert resolve_canvas(
        height=None, width=None, aspect_ratio=None, resolution_tier="2K", has_references=True,
    ) == (None, 2048)
    assert resolve_canvas(
        height=512, width=768, aspect_ratio=None, resolution_tier=None, has_references=False,
    ) == ((512, 768), 1024)
    with pytest.raises(InvalidArgumentError):
        resolve_canvas(
            height=500, width=768, aspect_ratio=None, resolution_tier=None, has_references=False,
        )
    with pytest.raises(InvalidArgumentError):
        resolve_canvas(
            height=512, width=768, aspect_ratio="1:1", resolution_tier=None, has_references=False,
        )
    with pytest.raises(InvalidArgumentError):
        preset_canvas("5:4", "1K")


def test_base_engine_preload_generate_and_guidance(
    models_root: Path, materialize_model_components, tmp_path: Path,
) -> None:
    materialize_model_components(models_root)
    store = FakeStore(_catalog(models_root, "my-style"))
    engine = _engine(store, loras=(LoraSelection("my-style", 0.8),))
    engine.preload()
    loaded = store.calls_of("load_components")[0]
    assert loaded["model"] == "qwen-image-2.1"
    assert loaded["components"] == {
        "transformer": "transformer-2.1-int8",
        "text_encoder": "text_encoder-qwen3vl8b-int8",
        "vae": "vae",
        "processor": "processor",
        "scheduler": "scheduler",
        "pipeline_index": "pipeline-index-2.1",
    }
    assert store.calls_of("loras") == [(LoraSelection("my-style", 0.8),)]

    output = tmp_path / "out" / "image.png"
    result = engine.generate(
        prompt="fox", output=output, aspect_ratio="3:2", resolution_tier="2K", seed=3,
    )
    request = store.calls_of("run")[-1]
    assert request.canvas == (1696, 2528) and request.output_resolution == 2048
    assert request.num_inference_steps is None
    assert request.true_cfg_scale == 1.0 and request.kv_cache is True
    assert result["output_path"] == str(output)
    assert result["seed"] == 3 and result["workflow"] == "base"
    assert {key: result[key] for key in ("model", *manifest.COMPONENT_OPTION_KEYS)} == {
        "model": "qwen-image-2.1",
        "model_precision": "int8",
        "text_encoder": "official",
        "text_encoder_precision": "int8",
        "prompt_enhancer": "off",
        "prompt_enhancer_precision": None,
    }
    assert result["components"] == loaded["components"]
    assert result["loras"] == [{"id": "my-style", "scale": 0.8}]

    engine.generate(
        prompt="sign", output=output, negative_prompt="blurry", num_inference_steps=25, cfg_start=0.6,
    )
    request = store.calls_of("run")[-1]
    assert (request.true_cfg_scale, request.cfg_start, request.num_inference_steps) == (3.0, 0.6, 25)

    reference = tmp_path / "ref.png"
    reference.write_bytes(b"png")
    engine.generate(prompt="edit", output=output, references=(str(reference),), kv_cache=False)
    request = store.calls_of("run")[-1]
    assert request.references == (reference,) and request.canvas is None and request.kv_cache is False

    for bad in (
        {"negative_prompt": "x", "true_cfg_scale": 1.0},
        {"true_cfg_scale": 0.5},
        {"cfg_start": 1.0, "true_cfg_scale": 3.0},
        {"cfg_start": 0.5},
        {"num_inference_steps": 0},
        {"seed": -1},
        {"loras": ("base-only",)},
        {"references": tuple(str(reference) for _ in range(11))},
    ):
        with pytest.raises(InvalidArgumentError):
            engine.generate(prompt="x", output=output, **bad)

    engine.validate_generation_options(
        loras=({"id": "my-style", "scale": 0.5},), aspect_ratio="1:1",
    )
    engine.close()
    engine.close()
    assert store.closed == 1


def test_turbo_engine_fixes_sampler(
    models_root: Path, materialize_model_components, tmp_path: Path,
) -> None:
    materialize_model_components(models_root, "qwen-image-2.1-turbo")
    store = FakeStore(_catalog(models_root, "my-style"))
    engine = _engine(store, model="qwen-image-2.1-turbo", loras=(LoraSelection("my-style", 1.0),))
    engine.preload()
    output = tmp_path / "o.png"
    result = engine.generate(prompt="p", output=output)
    assert result["num_inference_steps"] == 8 and result["true_cfg_scale"] == 1.0

    explicit = engine.generate(prompt="p", output=output, num_inference_steps=8)
    assert explicit["num_inference_steps"] == 8 and explicit["true_cfg_scale"] == 1.0

    for bad in (
        {"num_inference_steps": 4},
        {"negative_prompt": "x"},
        {"true_cfg_scale": 3.0},
        {"cfg_start": 0.5},
    ):
        with pytest.raises(InvalidArgumentError):
            engine.generate(prompt="p", output=output, **bad)


def test_engine_rejects_missing_components_and_incompatible_loras(
    models_root: Path, materialize_model_components,
) -> None:
    store = FakeStore(_catalog(models_root, "my-style", "base-only"))
    with pytest.raises(MissingDependencyError):
        _engine(store).preload()

    heretic = {
        "model_precision": "nvfp4",
        "text_encoder": "heretic",
        "text_encoder_precision": "nvfp4",
    }
    materialize_model_components(models_root)
    materialize_model_components(models_root, "qwen-image-2.1-turbo")
    materialize_model_components(models_root, **heretic)
    with pytest.raises(MissingDependencyError):
        _engine(
            FakeStore(_catalog(models_root / "empty")), loras=(LoraSelection("my-style", 1.0),),
        ).preload()
    with pytest.raises(InvalidArgumentError):
        _engine(
            store, model="qwen-image-2.1-turbo", loras=(LoraSelection("base-only", 1.0),),
        ).preload()

    _engine(store, loras=(LoraSelection("my-style", 1.0),), **heretic).preload()
    assert store.calls_of("load_components")[-1]["components"]["text_encoder"] == (
        "text_encoder-heretic-nvfp4"
    )

    with pytest.raises(
        MissingDependencyError,
        match="--component prompt_rewriter-pe-t2i-w4a8 --component prompt_rewriter-pe-i2i-w4a8",
    ):
        _engine(store, prompt_enhancer="official", prompt_enhancer_precision="w4a8").preload()

    materialize_model_components(
        models_root, prompt_enhancer="official", prompt_enhancer_precision="w4a8",
    )
    _engine(store, prompt_enhancer="official", prompt_enhancer_precision="w4a8").preload()
    assert list(store.calls_of("load_components")[-1]["components"])[2:4] == [
        "prompt_rewriter_t2i", "prompt_rewriter_i2i",
    ]

    text_encoder_store = FakeStore(_catalog(
        models_root / "te",
        "my-style",
        keys=(
            "text_encoder.layers.0.q_proj.lora_A.weight",
            "text_encoder.layers.0.q_proj.lora_B.weight",
        ),
    ))
    with pytest.raises(InvalidArgumentError):
        _engine(text_encoder_store, loras=(LoraSelection("my-style", 1.0),)).preload()


@pytest.mark.parametrize(("model", "component_options", "message"), [
    ("qwen-image-3", {}, "unknown model"),
    (
        "qwen-image-2.1-turbo",
        {"model_precision": "nvfp4"},
        r"no model_precision='nvfp4'; available: \['int8', 'bf16'\]",
    ),
    (
        "qwen-image-2.1",
        {"text_encoder_precision": "nvfp4"},
        "no text_encoder_precision='nvfp4' with text_encoder='official'",
    ),
    ("qwen-image-2.1", {"prompt_enhancer_precision": "int8"}, "with prompt_enhancer='off'"),
    ("qwen-image-2.1", {"prompt_enhancer": "staged"}, "no prompt_enhancer='staged'"),
])
def test_engine_rejects_component_options_the_model_does_not_offer(
    models_root: Path, model: str, component_options: dict, message: str,
) -> None:
    with pytest.raises(InvalidArgumentError, match=message):
        _engine(FakeStore(_catalog(models_root)), model=model, **component_options)


def test_lora_target_classification() -> None:
    assert classify_target("transformer.transformer_blocks.3.attn.to_q") == "attention"
    assert classify_target("diffusion_model.transformer_blocks.3.mlp.fc1") == "mlp"
    assert classify_target("lora_unet_transformer_blocks_3_attn_to_k") == "attention"
    assert classify_target("transformer.img_in") == "embedder"
    assert classify_target("text_encoder.layers.0.q_proj") == "text_encoder"
    assert classify_target("transformer.something_else") == "other"


def test_rewriter_output_parsing() -> None:
    assert parse_rewriter_output(
        '<think>x</think>{"rewritten_prompt": "A detailed scene", "wh_ratio": "2:3"}'
    ) == "A detailed scene"
    assert parse_rewriter_output(
        'Keep {the fox}.\n</think>\n\n{"rewritten_prompt": "Rainy night"}'
    ) == "Rainy night"
    assert parse_rewriter_output("Plain caption text") == "Plain caption text"
    assert parse_rewriter_output('{"other": 1} trailing') == '{"other": 1} trailing'
    with pytest.raises(ProviderExecutionError):
        parse_rewriter_output("<think>only</think>")


def test_request_estimates_follow_the_canvas_and_its_condition_images(tmp_path: Path) -> None:
    megapixel = 1024 * 1024
    store = QwenImageComponentStore(models_root=tmp_path, catalog=None)
    store.components = manifest.component_catalog(tmp_path).select("qwen-image-2.1-turbo", {})[1]
    store.vae = SimpleNamespace(block_streamer=SimpleNamespace(fixed_bytes=1024**3))
    shortfalls: dict[str, int] = {}
    store.residency = SimpleNamespace(shortfall=lambda name: shortfalls.get(name, 0))
    environment = SimpleNamespace(device_bytes=12 * 1024**3)
    assert store.size_request(megapixel, (), environment) == {
        "text_encoder": 1024**3,
        "transformer": 1300 * megapixel,
        "vae": 8400 * megapixel,
    }
    assert store.vae.use_tiling is False

    assert store.size_request(4 * megapixel, (4 * megapixel, 4 * megapixel), environment) == {
        "text_encoder": 1024**3 + 1200 * 8 * megapixel,
        "transformer": 1300 * 4 * megapixel + 3200 * 8 * megapixel + 512 * megapixel,
        "vae": 8400 * megapixel,
    }
    assert (
        store.vae.use_tiling,
        store.vae.tile_sample_min_height,
        store.vae.tile_sample_stride_width,
    ) == (True, 1024, 768)

    shortfalls["vae"] = 4 * 1024**3
    assert store.size_request(megapixel, (), environment)["vae"] == 8400 * megapixel // 4
    assert (
        store.vae.use_tiling,
        store.vae.tile_sample_min_height,
        store.vae.tile_sample_stride_width,
    ) == (True, 512, 384)


def test_a_request_run_again_after_running_out_of_memory_starts_from_the_same_noise(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[object] = []

    class FakeGenerator:
        def __init__(self, device: str) -> None:
            pass

        def manual_seed(self, seed: int) -> None:
            events.append(seed)

    class FakeResidency:
        def __init__(self) -> None:
            self.warnings: list[str] = []

        def run(self, _estimate, attempt):
            attempt()
            return attempt()

    image = SimpleNamespace(
        width=1024, height=1024, save=lambda target: Path(target).write_bytes(b"image"),
    )
    monkeypatch.setattr(
        QwenImageComponentStore,
        "_import",
        staticmethod(lambda _name: SimpleNamespace(Generator=FakeGenerator)),
    )
    store = QwenImageComponentStore(models_root=tmp_path, catalog=None)
    store.residency, store.distilled = FakeResidency(), True
    store.pipeline = lambda **_kwargs: events.append("pipeline") or [image]
    outcome = store.run(QwenImageGenerationRequest(
        prompt="a fox",
        output=tmp_path / "fox.png",
        workflow="turbo",
        canvas=(1024, 1024),
        output_resolution=1024,
        seed=7,
    ))
    assert (outcome["seed"], outcome["width"], outcome["caption"]) == (7, 1024, None)
    assert events == [7, "pipeline", 7, "pipeline"]
    assert (tmp_path / "fox.png").read_bytes() == b"image"


def test_server_load_options_merge_and_validate(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(server_command, "resolve_device", lambda value: value)
    unset = dict.fromkeys(manifest.COMPONENT_OPTION_KEYS)
    resolved = server_command.resolve_load_options(
        {
            "memory_plan": "streamed",
            "shared_gpu_memory": "6G",
            "loras": ["my-style:0.6"],
            "prompt_enhancer": "official",
            "text_encoder_precision": "w4a8",
        },
        device="cuda",
        memory_plan="auto",
        shared_gpu_memory="512M",
        attention_backend="sdpa",
        component_options={**unset, "model_precision": "bf16", "text_encoder_precision": "int8"},
        loras=(),
    )
    assert resolved["memory_plan"] == "streamed"
    assert resolved["component_options"] == {
        "model_precision": "bf16",
        "text_encoder": None,
        "text_encoder_precision": "w4a8",
        "prompt_enhancer": "official",
        "prompt_enhancer_precision": None,
    }
    assert resolved["shared_gpu_memory"] == 6 * 1024**3
    assert resolved["loras"] == (LoraSelection("my-style", 0.6),)
    for bad in (
        {"memory_plan": "nope"},
        {"unknown": 1},
        {"loras": "x"},
        {"device": 3},
        {"shared_gpu_memory": 6},
    ):
        with pytest.raises(server_command.InvalidRequestError):
            server_command.resolve_load_options(
                bad,
                device="cuda",
                memory_plan="auto",
                shared_gpu_memory=None,
                attention_backend="sdpa",
                component_options=unset,
                loras=(),
            )


def test_http_generation_uses_preloaded_engine(
    models_root: Path, materialize_model_components, wait_generation, tmp_path: Path,
) -> None:
    materialize_model_components(models_root)
    store = FakeStore(_catalog(models_root, "my-style"))
    engine = _engine(store, loras=(LoraSelection("my-style", 1.0),))
    engine.preload()
    session = EngineSession(
        provider_name="qwen-image-2.1", model=engine.model, engine=engine, params=PARAMS,
    )
    service = session.create_service()
    reference = tmp_path / "ref.png"
    reference.write_bytes(b"png")
    output = tmp_path / "out.png"
    with TestClient(
        create_app(
            service,
            runtime="image-generation-qwen-image",
            requested_device="cuda:0",
            resolved_device="cuda:0",
            auth_token="secret",
            state_file=tmp_path / "state.json",
            endpoint={"transport": "tcp", "host": "127.0.0.1", "port": 8765},
            parent_pid=0,
            lifecycle=ServerLifecycle(
                shutdown_hooks=(service.begin_shutdown,),
                close_hooks=(service.close, session.close),
            ),
        )
    ) as client:
        headers = {"Authorization": "Bearer secret"}
        info = client.get("/v1/modoforge/runtime/model", headers=headers).json()
        accepted = client.post(
            "/v1/image/generations",
            headers=headers,
            json={
                "model": engine.model,
                "prompt": "a fox",
                "output_path": str(output),
                "images": [{"path": str(reference)}],
                "negative_prompt": "blurry",
                "seed": 11,
                "resolution_tier": "2K",
                "loras": [{"id": "my-style", "scale": 0.5}],
                "extra_body": {
                    "modoforge": {
                        "num_inference_steps": 30,
                        "true_cfg_scale": 4.0,
                        "cfg_start": 0.5,
                        "kv_cache": False,
                    }
                },
            },
        )
        assert accepted.status_code == 202, accepted.text
        completed = wait_generation(client, accepted.json()["generation_id"], headers)
        missing_image = client.post(
            "/v1/image/generations",
            headers=headers,
            json={
                "model": engine.model,
                "prompt": "x",
                "output_path": str(output),
                "images": [{"path": str(tmp_path / "nope.png")}],
            },
        )
        conflict = client.post(
            "/v1/image/generations",
            headers=headers,
            json={
                "model": engine.model,
                "prompt": "x",
                "output_path": str(output),
                "height": 512,
                "width": 512,
                "aspect_ratio": "1:1",
            },
        )
        unknown_option = client.post(
            "/v1/image/generations",
            headers=headers,
            json={
                "model": engine.model,
                "prompt": "x",
                "output_path": str(output),
                "extra_body": {"modoforge": {"strength": 2}},
            },
        )

    assert completed["status"] == "completed", completed
    assert info["served_provider_identities"] == ["image-generation:qwen-image-2.1"]
    assert info["protocols"] == ["image-generation-v1"]
    request = store.calls_of("run")[-1]
    assert request.references == (reference,)
    assert request.canvas is None and request.output_resolution == 2048
    assert request.seed == 11 and request.loras == (LoraSelection("my-style", 0.5),)
    assert (
        request.num_inference_steps,
        request.true_cfg_scale,
        request.cfg_start,
        request.kv_cache,
    ) == (30, 4.0, 0.5, False)
    assert request.negative_prompt == "blurry"
    assert missing_image.status_code == 400 and "nope.png" in missing_image.text
    assert conflict.status_code == 422
    assert unknown_option.status_code == 400 and "strength" in unknown_option.text
    assert output.read_bytes() == b"png"
    assert store.closed == 1

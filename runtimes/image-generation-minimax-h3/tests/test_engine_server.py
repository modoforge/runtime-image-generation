"""Engine, LoRA compatibility, and HTTP server tests for MiniMax-H3-Image runtime."""

from __future__ import annotations

import json
import struct
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from modoforge_image_generation_minimax_h3_runtime import manifest
from modoforge_image_generation_minimax_h3_runtime.commands import server as server_command
from modoforge_image_generation_minimax_h3_runtime.param import PARAMS
from modoforge_image_generation_minimax_h3_runtime.providers import get_h3_image_provider
from modoforge_image_generation_minimax_h3_runtime.providers.lora import (
    LoraSelection,
    analyze_lora,
)
from modoforge_runtime_common.errors import InvalidArgumentError, MissingDependencyError
from modoforge_runtime_common.lora import LoraCatalog, LoraRecord, LoraSource
from modoforge_runtime_server_common.core.lifecycle import ServerLifecycle
from modoforge_runtime_server_common.image_generation.server import create_app
from modoforge_runtime_server_common.image_generation.service import EngineSession

ATTENTION_KEYS = (
    "transformer.transformer_blocks.0.attn.to_q.lora_A.weight",
    "transformer.transformer_blocks.0.attn.to_q.lora_B.weight",
)
ADALN_KEYS = (
    "transformer.transformer_blocks.0.adaln_proj.linear.lora_A.weight",
    "transformer.transformer_blocks.0.adaln_proj.linear.lora_B.weight",
)
HEAD_KEYS = (
    "transformer.pdd_proj_out.0.lora_A.weight",
    "transformer.pdd_proj_out.0.lora_B.weight",
)
STYLE = LoraRecord(
    id="my-style",
    display_name="My style",
    role="composable",
    category="style",
    workflows=("image",),
    source=LoraSource(repo="org/repo", revision="abc", filename="style.safetensors"),
)
SAMPLER = LoraRecord(
    id="two-step",
    display_name="Two step",
    role="sampler",
    category="style",
    workflows=("image",),
    source=LoraSource(repo="org/repo", revision="abc", filename="sampler.safetensors"),
)
SHARED = {
    "vae": "vae",
    "tokenizer": "tokenizer",
    "processor": "processor",
    "scheduler": "scheduler",
    "pipeline_index": "pipeline-index",
    "text_encoder_config": "text_encoder-config",
}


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
            "width": 2048,
            "height": 2048,
            "warnings": [],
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


def _catalog(root: Path, *downloaded: str, keys: tuple[str, ...] = ATTENTION_KEYS) -> LoraCatalog:
    catalog = LoraCatalog(
        root=manifest.loras_dir(root),
        builtin=(STYLE, SAMPLER),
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
    store: FakeStore, *, model: str = "minimax-h3-image-pruned", loras=(), **component_options: str,
):
    return get_h3_image_provider("minimax-h3-image").create_engine(
        model=model,
        component_options=component_options,
        device="cuda:0",
        memory_plan="staged",
        attention_backend="sdpa",
        loras=loras,
        store=store,
    )


def test_engine_preload_and_generate(
    models_root: Path, materialize_model_components, tmp_path: Path,
) -> None:
    materialize_model_components(models_root)
    store = FakeStore(_catalog(models_root, "my-style"))
    engine = _engine(store, loras=(LoraSelection("my-style", 0.8),))
    assert engine.pruned is True and engine.dtype_name == "bfloat16"
    with pytest.raises(InvalidArgumentError):
        engine.generate(prompt="fox", output=tmp_path / "early.png")

    engine.preload()
    components = {
        "transformer": "transformer-comfy-w4a8",
        "text_encoder": "text_encoder-comfy-int8",
        **SHARED,
    }
    assert store.calls_of("load_components")[0] == {
        "model": "minimax-h3-image-pruned",
        "components": components,
        "device": "cuda:0",
        "memory_plan": "staged",
        "shared_gpu_memory": 0,
        "attention_backend": "sdpa",
    }
    assert store.calls_of("loras") == [(LoraSelection("my-style", 0.8),)]
    assert engine.placement == {"memory_plan": "staged"}

    engine.warm()
    assert store.calls_of("warm") == [None]

    output = tmp_path / "out" / "image.png"
    result = engine.generate(
        prompt="fox", output=output, aspect_ratio="3:2", resolution_tier="4K", seed=3,
    )
    request = store.calls_of("run")[-1]
    assert request.canvas == (3360, 5024) and request.canvas_pixels == 4096 * 4096
    assert request.references == () and request.loras == (LoraSelection("my-style", 0.8),)
    assert result == {
        "provider": "minimax-h3-image",
        "model": "minimax-h3-image-pruned",
        "model_precision": "w4a8",
        "text_encoder_precision": "int8",
        "components": components,
        "output_path": str(output),
        "num_inference_steps": 6,
        "references": [],
        "loras": [{"id": "my-style", "scale": 0.8}],
        "seed": 3,
        "width": 2048,
        "height": 2048,
        "warnings": [],
    }

    engine.generate(prompt="sign", output=output)
    assert store.calls_of("run")[-1].canvas == (2048, 2048)
    assert store.calls_of("run")[-1].seed is None

    engine.generate(
        prompt="sign", output=output, height=1024, width=1536,
        loras=({"id": "my-style", "scale": 0.25},),
    )
    assert store.calls_of("run")[-1].canvas == (1024, 1536)
    assert store.calls_of("run")[-1].loras == (LoraSelection("my-style", 0.25),)

    first, second = tmp_path / "a.png", tmp_path / "b.png"
    engine.generate(
        prompt="swap <Picture 1> into <Picture 2>",
        output=output,
        references=(str(first), str(second)),
    )
    request = store.calls_of("run")[-1]
    assert request.references == (first, second)
    assert request.canvas is None and request.canvas_pixels == 2048 * 2048

    engine.generate(prompt="edit", output=output, references=(str(first),), aspect_ratio="9:16")
    assert store.calls_of("run")[-1].canvas == (2752, 1536)

    runs = len(store.calls_of("run"))
    for bad in (
        {"prompt": ""},
        {"seed": -1},
        {"height": 1000, "width": 1024},
        {"height": 1024},
        {"height": 1024, "width": 1024, "aspect_ratio": "1:1"},
        {"height": 8192, "width": 4096},
        {"aspect_ratio": "5:4"},
        {"resolution_tier": "1K"},
        {"loras": ("other-style",)},
        {"references": tuple(str(first) for _ in range(17))},
    ):
        with pytest.raises(InvalidArgumentError):
            engine.generate(**{"prompt": "x", "output": output, **bad})
    assert len(store.calls_of("run")) == runs

    engine.validate_generation_options(
        loras=({"id": "my-style", "scale": 0.5},), aspect_ratio="1:1",
    )
    engine.close()
    engine.close()
    assert store.closed == 1


def test_engine_rejects_missing_components_and_incompatible_loras(
    models_root: Path, materialize_model_components,
) -> None:
    store = FakeStore(_catalog(models_root, "my-style", "two-step"))
    with pytest.raises(MissingDependencyError) as missing:
        _engine(store).preload()
    assert missing.value.reason == "model_not_downloaded"

    materialize_model_components(models_root)
    materialize_model_components(models_root, "minimax-h3-image")
    with pytest.raises(MissingDependencyError) as absent:
        _engine(
            FakeStore(_catalog(models_root / "empty")), loras=(LoraSelection("my-style", 1.0),),
        ).preload()
    assert absent.value.reason == "lora_not_downloaded"
    with pytest.raises(InvalidArgumentError) as role:
        _engine(store, loras=(LoraSelection("two-step", 1.0),)).preload()
    assert role.value.reason == "lora_role_invalid"

    _engine(store, loras=(LoraSelection("my-style", 1.0),)).preload()
    with pytest.raises(MissingDependencyError, match="models pull --component text_encoder-comfy-nvfp4`"):
        _engine(store, text_encoder_precision="nvfp4").preload()

    materialize_model_components(models_root, text_encoder_precision="nvfp4")
    _engine(store, text_encoder_precision="nvfp4").preload()
    assert store.calls_of("load_components")[-1]["components"] == {
        "transformer": "transformer-comfy-w4a8",
        "text_encoder": "text_encoder-comfy-nvfp4",
        **SHARED,
    }

    adaln_store = FakeStore(_catalog(models_root / "adaln", "my-style", keys=ADALN_KEYS))
    with pytest.raises(InvalidArgumentError) as pruned:
        _engine(adaln_store, loras=(LoraSelection("my-style", 1.0),)).preload()
    assert pruned.value.reason == "lora_pruned_incompatible"

    official = _engine(
        adaln_store, model="minimax-h3-image", loras=(LoraSelection("my-style", 1.0),),
    )
    official.preload()
    assert official.pruned is False
    assert official.component_options == {
        "model_precision": "bf16", "text_encoder_precision": "bf16",
    }

    head_store = FakeStore(_catalog(models_root / "heads", "my-style", keys=HEAD_KEYS))
    with pytest.raises(InvalidArgumentError) as heads:
        _engine(head_store, model="minimax-h3-image", loras=(LoraSelection("my-style", 1.0),)).preload()
    assert heads.value.reason == "lora_targets_unsupported"


@pytest.mark.parametrize(("model", "component_options", "message"), [
    ("minimax-h3-image-fp8", {}, "unknown model"),
    (
        "minimax-h3-image",
        {"model_precision": "w4a8"},
        r"no model_precision='w4a8'; available: \['bf16'\]",
    ),
    (
        "minimax-h3-image-pruned",
        {"text_encoder_precision": "w4a8"},
        r"no text_encoder_precision='w4a8'; available: \['int8', 'bf16', 'nvfp4'\]",
    ),
])
def test_engine_rejects_component_options_the_model_does_not_offer(
    models_root: Path, model: str, component_options: dict, message: str,
) -> None:
    with pytest.raises(InvalidArgumentError, match=message):
        _engine(FakeStore(_catalog(models_root)), model=model, **component_options)


def test_server_load_options_merge_and_validate(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(server_command, "resolve_device", lambda value: value)
    unset = dict.fromkeys(manifest.COMPONENT_OPTION_KEYS)
    resolved = server_command.resolve_load_options(
        {
            "memory_plan": "streamed",
            "shared_gpu_memory": "6G",
            "loras": ["my-style:0.6"],
            "text_encoder_precision": "nvfp4",
        },
        device="cuda",
        memory_plan="auto",
        shared_gpu_memory="512M",
        attention_backend="sdpa",
        component_options={"model_precision": "int8", "text_encoder_precision": "bf16"},
        loras=(),
    )
    assert resolved == {
        "device": "cuda",
        "memory_plan": "streamed",
        "shared_gpu_memory": 6 * 1024**3,
        "attention_backend": "sdpa",
        "component_options": {"model_precision": "int8", "text_encoder_precision": "nvfp4"},
        "loras": (LoraSelection("my-style", 0.6),),
    }
    defaults = server_command.resolve_load_options(
        {},
        device="cuda:1",
        memory_plan="auto",
        shared_gpu_memory=None,
        attention_backend="sage",
        component_options=unset,
        loras=("a", "b:2"),
    )
    assert defaults["shared_gpu_memory"] == 0 and defaults["attention_backend"] == "sage"
    assert defaults["component_options"] == unset
    assert defaults["loras"] == (LoraSelection("a", 1.0), LoraSelection("b", 2.0))
    for bad in (
        {"memory_plan": "nope"},
        {"attention_backend": "flex"},
        {"unknown": 1},
        {"loras": "x"},
        {"device": 3},
        {"shared_gpu_memory": 6},
        {"prompt_enhancer": "official"},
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
        provider_name="minimax-h3-image", model=engine.model, engine=engine, params=PARAMS,
    )
    service = session.create_service()
    reference = tmp_path / "ref.png"
    reference.write_bytes(b"png")
    output = tmp_path / "out.png"
    with TestClient(
        create_app(
            service,
            runtime="image-generation-minimax-h3",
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
        body = {"model": engine.model, "prompt": "x", "output_path": str(output)}
        accepted = client.post(
            "/v1/image/generations",
            headers=headers,
            json={
                "model": engine.model,
                "prompt": "put <Picture 1> on a beach",
                "output_path": str(output),
                "images": [{"path": str(reference)}],
                "seed": 11,
                "resolution_tier": "4K",
                "loras": [{"id": "my-style", "scale": 0.5}],
            },
        )
        assert accepted.status_code == 202, accepted.text
        completed = wait_generation(client, accepted.json()["generation_id"], headers)
        sized = client.post(
            "/v1/image/generations",
            headers=headers,
            json={**body, "extra_body": {"modoforge": {"width": 2400, "height": 1792, "seed": 5}}},
        )
        assert sized.status_code == 202, sized.text
        sized_done = wait_generation(client, sized.json()["generation_id"], headers)
        rejected = {
            "missing image": client.post(
                "/v1/image/generations",
                headers=headers,
                json={**body, "images": [{"path": str(tmp_path / "nope.png")}]},
            ),
            "size conflict": client.post(
                "/v1/image/generations",
                headers=headers,
                json={**body, "height": 2048, "width": 2048, "aspect_ratio": "1:1"},
            ),
            "negative prompt": client.post(
                "/v1/image/generations",
                headers=headers,
                json={**body, "negative_prompt": "blurry"},
            ),
            "step count": client.post(
                "/v1/image/generations",
                headers=headers,
                json={**body, "extra_body": {"modoforge": {"num_inference_steps": 4}}},
            ),
            "unpreloaded lora": client.post(
                "/v1/image/generations",
                headers=headers,
                json={**body, "loras": [{"id": "other", "scale": 1.0}]},
            ),
            "other model": client.post(
                "/v1/image/generations",
                headers=headers,
                json={**body, "model": "minimax-h3-image"},
            ),
        }

    assert completed["status"] == "completed", completed
    assert sized_done["status"] == "completed", sized_done
    assert info["served_provider_identities"] == ["image-generation:minimax-h3-image"]
    assert info["protocols"] == ["image-generation-v1"]
    runs = store.calls_of("run")
    assert len(runs) == 2
    assert runs[0].references == (reference,)
    assert runs[0].canvas is None and runs[0].canvas_pixels == 4096 * 4096
    assert runs[0].seed == 11 and runs[0].loras == (LoraSelection("my-style", 0.5),)
    assert runs[0].prompt == "put <Picture 1> on a beach"
    assert runs[1].canvas == (1792, 2400) and runs[1].seed == 5 and runs[1].references == ()
    assert {name: response.status_code for name, response in rejected.items()} == {
        "missing image": 400,
        "size conflict": 422,
        "negative prompt": 400,
        "step count": 400,
        "unpreloaded lora": 400,
        "other model": 409,
    }
    assert "nope.png" in rejected["missing image"].text
    assert "negative_prompt" in rejected["negative prompt"].text
    assert "step" in rejected["step count"].text.lower()
    assert "other" in rejected["unpreloaded lora"].text
    assert output.read_bytes() == b"png"
    assert store.closed == 1

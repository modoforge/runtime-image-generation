# image-generation-moss-image runtime

[中文文档](README.zh-CN.md)

## Overview

Standalone runtime for MOSS-Image text-to-image generation (OpenMOSS, Apache-2.0): a 5B
single-stream DiT on a Qwen3.5-9B text encoder and the FLUX.2 VAE, with strong Chinese and
English text rendering and JSON layout control. The upstream `pipeline_moss_image.py` is
vendored (`providers/moss_pipeline.py`) so nothing runs with `trust_remote_code`.

One provider (`moss-image`) serves both models, `moss-image-base` and `moss-image-sft` (the
default). They share the sampler:
flow-matching Euler, 50 steps, CFG 3.0, shift 5, negative-branch layer skipping at block 22.

## Models and weights

`--model` names the network. The weight files that run it are components, chosen by the
component options; each may be left out:

| option | values | when omitted |
|---|---|---|
| `--model-precision` | `int8`, `bf16` | `int8` |
| `--text-encoder` | `official`, `heretic` | `official` |
| `--text-encoder-precision` | `int8`, `bf16`; `official` also `w4a8` | `int8` |

An omitted option takes the model's first choice that fits the options before it, and a
later option never changes an earlier one: `--text-encoder heretic --text-encoder-precision w4a8`
is an error, because the Heretic encoder has no 4-bit file. The manifest states this per
model: `component_options` maps the option values to component ids, `components` lists what
every choice uses (`tokenizer`, `vae`, `scheduler`), and `supported_components` holds each
component's files, size, license, quantization and memory. Every component is a published
artefact, so nothing is built locally. `models list` reports each component's `downloaded`
state, and a model as downloaded once one choice of every option is complete.

| component | source |
|---|---|
| transformer `bf16` | official diffusers export of `MOSS-Image-Base` / `MOSS-Image-SFT` (10.2 GB) |
| transformer `int8` | Comfy-Org `moss_image_*_int8_convrot` (5.4 GB) |
| text encoder `official` | Qwen3.5-9B: Comfy-Org `qwen3.5_9b_bf16` (19.3 GB), `qwen3.5_9b_int8_convrot` (9.7 GB), `qwen3.5_9b_w4a8_gptq` (7.3 GB) |
| text encoder `heretic` | `pottokao/MOSS-Image-Text-Encoder-Heretic` (refusal-ablated Qwen3.5-9B, Apache-2.0): bf16 shards and INT8 ConvRot |

The transformer and text encoder options are independent of each other. What the usual
pairings need:

| `--model-precision` | `--text-encoder-precision` | download | free VRAM in GiB: `resident` / `staged` / `streamed` | with `--prompt-enhancer on` |
|---|---|---|---|---|
| `bf16` | `bf16` | ≈30 GB | 31.9 / 17.4 / 5.3 | 33.8 / 21.3 / 21.3 |
| `int8` | `int8` (the default) | ≈15 GB | 20.7 / 10.6 / 4.5 | 21.7 / 13.5 / 13.5 |
| `int8` | `w4a8` | ≈13 GB | 18.3 / 8.1 / 4.7 | 19.2 / 11.1 / 11.1 |

The VRAM columns are derived from the per-component declarations in the manifest: what a 1M
request needs free under each `--memory-plan` level. A model's `memory` table states it for
the default options; any other combination is admitted against the same declarations when
the engine starts.
`resident` counts the VAE decoding the canvas whole (it tiles only when the device cannot
hold the frame at all).
`streamed` additionally wants the transformer's blocks in host RAM (12.9 GiB for `bf16`,
8.4 for `int8`); with less they are read from disk every step.

Every transformer and text encoder, bf16 shards included, goes through the shared
`modoforge_runtime_common.comfy_quant` loader: the safetensors headers decide the residency
budget before any tensor is read, Comfy-Org's quantized files (INT8 ConvRot, grouped W4A8 with
a Lloyd-Max codebook) become comfy-kitchen `QuantizedTensor` weights, and both block stacks
can stream from the checkpoint per forward. INT8 and W4A8 kernels need the comfy-kitchen
CUDA backend (a cu130 torch build) and an Ampere-or-newer GPU; `doctor` reports which
formats run natively. LoRAs load on every precision: PEFT keeps the quantized weight as its base
layer and adds the adapter in bf16.

Every text encoder component is the complete Qwen3.5-9B checkpoint (with `lm_head`), so the
same weights double as the prompt enhancer. Pinned revisions: `OpenMOSS-Team/MOSS-Image-SFT`
`f972bd4b`, `MOSS-Image-Base` `85975793`, `Comfy-Org/MOSS-Image` `2929efe3`, Heretic `9f4a2b40`.

```bash
bin/models-pull --model moss-image-sft                                  # the default options
bin/models-pull --model moss-image-sft --text-encoder-precision w4a8    # adds the 4-bit encoder only
bin/models-pull --model moss-image-base --model-precision bf16 --text-encoder heretic --text-encoder-precision bf16
bin/models-pull --component text_encoder-heretic-int8                   # one component by id
```

`--model` pulls the components its options select and skips the ones already complete, so a
second precision or encoder only downloads its own files.

## Canvas

Dimensions are multiples of 16 between 0.25 and 4 megapixels. `--width/--height` win;
otherwise `--aspect-ratio` picks a preset at `--resolution-tier` (`1M` ≈ 1024², `1.5M`,
`2M`), defaulting to 1024×1024. A layout draft fixes the canvas to its own dimensions.

## Prompts and layouts

The prompt may be a caption, a tag sequence, or a compiled layout JSON object
(`summary` + flat `items` with `[y_min, x_min, y_max, x_max]` boxes relative to the canvas
centre, `bbox_coord_space: abs_centralized`, `bbox_format: yxyx`). `--layout FILE` accepts
either that compiled form or the pixel draft used by the official prompt-enhancer skill
(`width`/`height`, `[x_min, y_min, x_max, y_max]` boxes from the top-left, `abs`/`xyxy`); a
draft is compiled into the model prompt and pins the canvas. Pass either `--prompt` or
`--layout`, not both.

Recommended negative prompt: `nsfw, worst quality, bad anatomy, watermark, jpeg artifact`.

## Prompt enhancer

`--prompt-enhancer on` loads the text encoder component as `Qwen3_5ForConditionalGeneration`
(the same weights plus `lm_head`), expands a short idea into the dense caption MOSS-Image was
trained on, and samples from that caption; it is returned as `caption` in the result. Layout
JSON prompts are never rewritten. `off` (default) passes the prompt as written. With
`--text-encoder heretic` the enhancer runs on the Heretic weights.

## Guidance

`--guidance-scale` (default 3.0, recommended 3–6; 1 disables guidance and the negative
prompt), `--uncond-skip-layers` (default `22`; comma-separated block indices skipped in the
negative branch, `none` to disable), and optional positive-branch skip-layer guidance via
`--slg-layers 24 --slg-scale 3`.

## LoRAs

LoRAs are managed assets addressed by id, never by path. The catalogue ships one builtin:

| id | role | notes |
|---|---|---|
| `nsfw-uncensored` | composable / concept | `axiomofmind/Moss-image-nsfw-uncensored-lora` rank-16 PEFT adapter, trigger word `moss_xvstyle`, default scale 0.8 (0.7–0.9), tags `adult`; not pulled automatically |

```bash
bin/loras pull --id nsfw-uncensored
bin/loras add --id my-style --repo org/repo --revision <sha> --filename style.safetensors --category style --workflow sft --workflow base --pull
bin/loras inspect --id my-style
```

PEFT (`transformer.layers.N.proj.q.lora_A.weight`) and ComfyUI (`diffusion_model.…lora_down`)
layouts are converted to diffusers' adapter API; kohya names and fused-`qkv` adapters are
rejected. Up to four composable LoRAs stack per request as `--lora id[:scale]`.

## Generate

The inference runtime requires Python 3.12 and installs `transformers==5.26.0`, `huggingface-hub==2.5.0`, and `diffusers==0.43.0`.

```bash
bin/generate --model moss-image-sft \
  --prompt 'A wide view of a refrigerator with a sticky note handwritten in Chinese: "记得买牛奶和鸡蛋！"' \
  --negative-prompt "worst quality, bad anatomy" --aspect-ratio 3:4 --resolution-tier 1.5M \
  --seed 42 --output /abs/out.png

bin/generate --model moss-image-sft --layout /abs/poster-draft.json --output /abs/poster.png
bin/generate --model moss-image-sft --prompt-enhancer on --prompt "ceramic cup campaign" --output /abs/cup.png
bin/generate --model moss-image-base --model-precision bf16 --text-encoder-precision bf16 --prompt "a fox" --output /abs/fox.png
```

`--memory-plan` and `--prompt-enhancer` are startup policies and the component options
decide the weights; all of them are startup-only in the server (load options `memory_plan`,
`prompt_enhancer`, `model_precision`, `text_encoder`, `text_encoder_precision`). The result
of a generation and the server's load options report the completed options and the
component ids behind them. Loading only binds each component to its weight
files; a component reaches the device when the pipeline first runs it, and idle ones give
room back (last blocks first) when a later phase needs it. The levels name what a placement
amounts to: `resident` (everything stays loaded), `staged` (every component takes the device
whole, phase by phase) and `streamed` (a block stack, the text encoder's layers or the
transformer's blocks, runs with part of its blocks streamed from the checkpoint). `auto`
degrades as far as the device needs and reports the level it reached; a named level forbids
anything slower. With `--prompt-enhancer on` the text model generates token by token, so it
only runs whole: it takes the device for the prompt phase and gives room back to the
transformer.

The manifest declares for every weight component the levels it can run at and what it occupies
once loaded (`memory_plans`, `memory`: trunk, block count, largest block and all blocks of a
stack, or the whole size of a component that never streams; the text encoder declares its
enhancer role separately), and each model's `memory` table is derived from those
declarations for its default options. A plan the device cannot hold fails with `memory_plan_unfit` before anything is
loaded: at startup for a default request, and at the start of any request whose canvas needs
more. Placement is sized per request: denoising and decoding activations are estimated from
the canvas, and a canvas whose decode does not fit the device is decoded in the largest tiles
that do. Host RAM too small for a streamed transformer's blocks does not fail the request; it
is reported in the result's `warnings`. Estimates can fall short: a request that runs out of
device memory is run again from its start, up to twice, with the component that ran out
admitted on more, and a VAE that ran out decoding a canvas whole decodes it in tiles. The
shortfall is logged and up to 1 GiB of it kept for later requests; the request fails with
`out_of_memory` only when the device cannot hold it then either.

The device budget is the VRAM free at startup, probed again per request; on WDDM drivers
(Windows, WSL2), which page VRAM to host RAM instead of failing, the allocator is capped at
it. The host budget is available RAM (cgroup limits included): the blocks a streamed
transformer re-reads every step stay in host RAM as far as it reaches, everything else is
read from the checkpoint when needed. The server loads the transformer before it reports
ready and lists the planned placement in its load options; `doctor` prints both budgets and
what each level of the default model needs beside them.

`--shared-gpu-memory <size>` (`8G`, `8GB`, `512M`, `512MB`; load option `shared_gpu_memory`
in the server) states how much host RAM a WDDM driver may lend the run as shared GPU memory;
other platforms refuse it. A request the device budget cannot hold is then admitted against
the budget plus this amount instead of failing with `memory_plan_unfit`, and the allocator cap
rises with it (torch cannot cap above the card's own memory; past that only the driver bounds
the process). The driver puts whatever is allocated once the card is full into host RAM and
never moves it back, however idle the older allocations are, so this buys admission, not
speed: components still take turns and stream against the device budget, what overflows runs
an order of magnitude slower, and the result's `warnings` say when a component needs more
than the device budget or reserved more than it was admitted on. The lent memory is the
Windows host's RAM, which the host budget measured inside WSL does not see: leave room for it.

`scripts/validate_memory_manifest.py` (run with the runtime's Python) compares the declared
sizes with the downloaded weight files, header by header; `--print` emits them in the form
the manifest declares, `--activations` runs a default request and compares each phase's
measured growth with its estimate. Loading itself refuses weights that depart from their
declaration.

## Server

```bash
bin/server run --model moss-image-sft --lora nsfw-uncensored:0.8 \
  --state-file /tmp/moss-image.json --parent-pid $$ --transport tcp
```

Protocol `image-generation-v1`: `POST /v1/image/generations`, `GET`/`DELETE`
`/v1/image/generations/{id}`. Layout prompts are sent as the `prompt` string; `images`
(condition images) are rejected because MOSS-Image has no reference-image path. Composable
LoRAs are preloaded at startup; requests may re-weight them but cannot add new ids.
Concurrency is 1.

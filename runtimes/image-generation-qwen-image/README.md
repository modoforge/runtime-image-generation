# image-generation-qwen-image runtime

[中文文档](README.zh-CN.md)

## Overview

Standalone runtime for Qwen-Image 2.1 text-to-image generation and image editing
through the diffusers `QwenImage21` modular pipeline. One provider (`qwen-image-2.1`)
serves both models; the model decides the sampling contract:

| model | sampler contract |
|---|---|
| `qwen-image-2.1` (base) | 40 steps by default (`--num-inference-steps`), optional classifier-free guidance via `--true-cfg-scale` + `--negative-prompt`, `--cfg-start` to apply guidance only to the tail of the schedule |
| `qwen-image-2.1-turbo` (distilled, the default) | 8 steps fixed by the checkpoint's sigma grid, no guidance, no negative prompt |

Both models generate from text, edit with up to 10 ordered condition images
(`--reference`, repeatable) and produce native RGBA output when the prompt asks for a
transparent image (save as PNG to keep the alpha channel).

## Models and weights

`--model` names the network. The weight files that run it are components, chosen by the
component options; each may be left out:

| option | values | when omitted |
|---|---|---|
| `--model-precision` | `int8`, `bf16`; the base model also `nvfp4`, `nvfp4-t3` | `int8` |
| `--text-encoder` | `official`, `heretic` | `official` |
| `--text-encoder-precision` | `int8`, `bf16`, `w4a8`; `heretic` also `nvfp4` | `int8` |
| `--prompt-enhancer` | `off`, `official` | `off` |
| `--prompt-enhancer-precision` | `int8`, `w4a8` | `int8` once the enhancer is on |

An omitted option takes the model's first choice that fits the options before it, and a
later option never changes an earlier one: `--text-encoder-precision nvfp4` without
`--text-encoder heretic` is an error, not a switch of encoder. The manifest states this per
model: `component_options` maps the option values to component ids, `components` lists what
every choice uses (VAE, processor, scheduler, pipeline index), and `supported_components`
holds each component's files, size, license and memory. `models list` reports each
component's `downloaded` state, and a model as downloaded once one choice of every option
is complete.

| component | source |
|---|---|
| transformer `bf16` | `Qwen/Qwen-Image-2.1@d26bb612` / `Qwen-Image-2.1-Turbo@fc13ba19` diffusers shards (14.2 GB) |
| transformer `int8` | `Comfy-Org/Qwen-Image-2.1@aacf31a6` `int8_convrot` single file (7.3 GB), base and turbo |
| transformer `nvfp4` / `nvfp4-t3` | `pottokao/Qwen-Image-2.1-DiT-NVFP4-ComfyUI@38cf3d16` (4.2 GB all-NVFP4 / 5.0 GB with blocks 0-3 and 28-31 in MXFP8), base only |
| text encoder `official` | Qwen3-VL-8B: `bf16` shards (17.5 GB), Comfy-Org `int8_convrot` (9.4 GB) and `w4a8` (6.3 GB) |
| text encoder `heretic` | `pottokao/Qwen-Image-2.1-Text-Encoder-Heretic` (refusal-ablated, Apache-2.0): `bf16` shards, `int8_convrot`, `w4a8`, `nvfp4` (6.3 GB) |

The transformer and text encoder options are independent of each other. What the usual
pairings need:

| `--model-precision` | `--text-encoder-precision` | for | free VRAM in GiB: `resident` / `staged` / `streamed` |
|---|---|---|---|
| `bf16` | `bf16` | reference quality | 39.2 / 18.1 / 5.9 |
| `int8` | `int8` | the default | 25.6 / 11.0 / 4.9 |
| `int8` | `w4a8` | the 4-bit encoder whose kernels are native from Ampere on; the smallest pairing for turbo | 22.8 / 8.8 / 4.8 |
| `nvfp4` / `nvfp4-t3` | `w4a8`, or `nvfp4` with `--text-encoder heretic` | Blackwell, base model | 20.0 / 8.2 / 4.8 (`t3`: 20.7 / 8.2 / 4.8) |

The VRAM column is what a 1K request without a prompt rewriter needs free under each
`--memory-plan` level, derived from the per-component declarations (see [Generate](#generate)).
A model's `memory` table in the manifest states it for the default options; any other
combination is admitted against the same declarations when the engine starts.
`resident` counts the VAE decoding the canvas whole
(it tiles only when the device cannot hold the frame at all); `streamed` additionally wants
the transformer's
blocks in host RAM (17 GiB for `bf16`, 10.5 for `int8`, about 8 for the NVFP4 files); with
less they are read from disk every step.

Quantized components are ComfyUI-layout checkpoints executed through comfy-kitchen kernels
(`comfy_quant` descriptors next to each weight). INT8 and W4A8 have native kernels from
Ampere (sm80) on; NVFP4 and MXFP8 need Blackwell (sm100/sm120) for theirs and run through
dequantization everywhere else (`doctor` prints which formats are native on this GPU).

LoRAs load on every precision: PEFT keeps the quantized weight as its base layer and adds the
adapter in bf16.

```bash
bin/models-pull --model qwen-image-2.1-turbo                               # the default options
bin/models-pull --model qwen-image-2.1 --model-precision nvfp4 --text-encoder heretic --text-encoder-precision nvfp4
bin/models-pull --model qwen-image-2.1-turbo --prompt-enhancer official    # adds both prompt rewriters
bin/models-pull --component text_encoder-heretic-w4a8                      # one component by id
```

`--model` pulls the components its options select and skips the ones already complete, so a
second precision or encoder only downloads its own files.

The Qwen-Image 2.1 DiT, VAE and pipeline configs are released under the Qwen Research License
(non-commercial). Both text encoders are Apache-2.0: the official one is byte-identical to
`Qwen/Qwen3-VL-8B-Instruct` (and shared by both models), the Heretic one is its
refusal-ablated derivative. Each component lists its license.

## Canvas

`--width/--height` (multiples of 32) win; otherwise `--aspect-ratio` picks an official
preset at `--resolution-tier` (`1K` = 1024 side, `2K` = native 2048 side). Edits without
an explicit size follow the last condition image's aspect ratio at the tier's side length.

## LoRAs

LoRAs are managed assets addressed by id, never by path:

```bash
bin/loras add --id my-style --repo org/repo --revision <sha> --filename style.safetensors --category style --workflow base --workflow turbo --pull
bin/loras import --id brand --file /abs/brand.safetensors --category character --workflow base
bin/loras list
bin/loras inspect --id brand
```

Key-layout conversion is left to diffusers; the runtime only classifies targets (attention,
MLP, embedders, text encoder) and rejects text-encoder adapters. Up to four composable LoRAs
stack per request as `--lora id[:scale]`.

## Prompt rewriting

`--prompt-enhancer official` adds Comfy-Org's quantized `Qwen/Qwen-Image-2.1-PE-T2I`
(text-to-image) and `PE-I2I` (editing) rewriters as the first components, in
`--prompt-enhancer-precision int8` (the default) or `w4a8`; both must be downloaded before
the engine starts. The one a
request needs comes onto the device (idle components give room), expands the prompt into the
long caption the model was trained on and gives the room back to sampling. The editing
rewriter reads the condition images downscaled to share one megapixel. The caption is
returned as `caption` in the result. `off` (default) passes the prompt as written.
A rewriter generates token by token and so only runs whole: it needs 14.7 GiB of free VRAM
(`int8`) or 11.9 GiB (`w4a8`) whatever the memory plan, and a server whose device has less
fails at startup.

## Generate

The inference runtime requires Python 3.12 and installs `transformers==5.26.0`, `huggingface-hub==2.5.0`, and `diffusers==0.43.0`.

```bash
bin/generate --model qwen-image-2.1-turbo \
  --prompt 'A neon shop sign that reads "QWEN IMAGE 2.1", rainy night' \
  --aspect-ratio 16:9 --resolution-tier 2K --seed 42 --output /abs/out.png

bin/generate --model qwen-image-2.1 --text-encoder heretic \
  --prompt "Change the background to a sunset beach" --reference /abs/input.png \
  --negative-prompt "blurry" --true-cfg-scale 3 --cfg-start 0.6 --num-inference-steps 25 \
  --output /abs/edit.png
```

`--memory-plan` and `--attention-backend` are hardware policies and the component options
choose the weights; all of them are startup-only in the server (load options `memory_plan`,
`model_precision`, `text_encoder`, ...). The result, and the server's load options, report
the options as completed and the component ids behind them.

`--memory-plan` bounds how the components share the device. Loading only binds each
component to its weight files, official bf16 shards and quantized files alike; a component
reaches the device when the pipeline first runs it, and idle ones give room back (last
blocks first) when a later phase needs it. The levels name what a placement amounts to:
`resident` (everything stays loaded), `staged` (every component takes the device whole, phase
by phase) and `streamed` (a block stack, the text encoder's layers or the transformer's
blocks, runs with part of its blocks streamed from the checkpoint). `auto` degrades as far as
the device needs and reports the level it reached; a named level forbids anything slower.

The manifest declares for every weight component the levels it can run at and what it occupies
once loaded (`memory_plans`, `memory`: trunk, block count, largest block and all blocks of a
stack, or the whole size of a component that never streams), and each model's `memory` table
is derived from those declarations for its default options. A plan the device cannot hold fails with
`memory_plan_unfit` before anything is loaded: at startup for a default request, and at the
start of any request whose canvas or condition images need more. Placement is sized per
request: encoding, denoising and decoding activations are estimated from the canvas and its
condition images, and a canvas whose decode does not fit the device is decoded in the largest
tiles that do. Host RAM too small for a streamed transformer's blocks does not fail the
request; it is reported in the result's `warnings`. Estimates can fall short: a request that
runs out of device memory is run again from its start, up to twice, with the component that ran
out admitted on more, and a VAE that ran out decoding a canvas whole decodes it in tiles. The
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
bin/server run --model qwen-image-2.1-turbo --lora my-style \
  --state-file /tmp/qwen-image.json --parent-pid $$ --transport tcp
```

Protocol `image-generation-v1`: `POST /v1/image/generations`, `GET`/`DELETE`
`/v1/image/generations/{id}`. Composable LoRAs are preloaded at startup; requests may
re-weight them but cannot add new ids. Concurrency is 1.

# image-generation-flux runtime

[中文文档](README.zh-CN.md)

## Overview

Standalone runtime for Black Forest Labs' FLUX.2 [klein] and FLUX 3 Image Klein text-to-image
generation and image editing. One provider (`flux`) serves every model; the model picks the
engine family and the sampling contract:

| model | engine | sampler contract |
|---|---|---|
| `flux2-klein-4b`, `flux2-klein-9b` (distilled) | diffusers `Flux2KleinPipeline` | 4 steps fixed, no guidance, no negative prompt |
| `flux2-klein-base-4b`, `flux2-klein-base-9b` | diffusers `Flux2KleinPipeline` | 50 steps by default, `--guidance-scale` (default 4.0) against a fixed empty negative |
| `flux3-klein` (flow-map distilled) | diffusers FLUX 3 modular pipeline | 16 steps by default, 4–16 accepted, no guidance, no negative prompt |
| `flux3-klein-base` | diffusers FLUX 3 modular pipeline | 50 steps by default, `--guidance-scale` (default 3.5) + `--negative-prompt` |

Both families generate from text and edit or compose with up to 10 ordered reference images
(`--reference`, repeatable). FLUX 3 adds layout boxes (`--box`) and the prompt upsampler; each
model's `capabilities` list (`layout_boxes`, `negative_prompt`) and its `component_options` tell
clients what it accepts. FLUX.1 and FLUX.2 [dev] are not supported. The default model is
`flux2-klein-4b` (`flux3-klein` for the FLUX 3 family).

## Models and weights

`--model` names the network. The weight files that run it are components, chosen by the
component options; each may be left out:

| option | `flux2-klein[-base]-4b` | `flux2-klein[-base]-9b` | `flux3-klein[-base]` | when omitted |
|---|---|---|---|---|
| `--model-precision` | `bf16` | `bf16` | `bf16`, `int8`, `nvfp4` | `bf16` |
| `--text-encoder` | `official`, `abliterated` | `official`, `abliterated` | `official`, `abliterated` | `official` |
| `--text-encoder-precision` | `bf16`, `fp4` | `bf16`, `fp8`, `fp4` | `bf16`, `int8` | `bf16` |
| `--vae-decoder` | `full`, `small` | `full`, `small` | `full` | `full` |
| `--prompt-enhancer` | `off` | `off` | `off`, `official`, `abliterated` | `off` |
| `--prompt-enhancer-precision` | | | `int8`, `w4a8`, `bf16` | `int8` once the enhancer is `official` |

An omitted option takes the model's first choice that fits the options before it, and a
later option never changes an earlier one. The abliterated text encoders and prompt upsampler
exist as `bf16` only, so `--text-encoder abliterated --text-encoder-precision int8` is an
error, not a switch of encoder; so is a value the model does not offer, such as
`--prompt-enhancer official` with a `flux2-*` model. The manifest states this per model:
`component_options` maps the option values to component ids, `components` lists what every
choice uses (tokenizer, scheduler, pipeline index), and `supported_components` holds each
component's files, size, license, memory and whether its repository is `gated`. `models list`
reports each component's `downloaded` state, and a model as downloaded once one choice of
every option is complete.

Every component is a published file; nothing is built locally:

| component | source |
|---|---|
| transformer, FLUX.2 | `bf16` only (no quantized FLUX.2 [klein] DiT is published): `FLUX.2-klein-4B@e7b7dc27` / `-base-4B@a3b4f484` (7.8 GB), `FLUX.2-klein-9B@92196c8e` / `-base-9B@32773329` (18.2 GB) |
| transformer, FLUX 3 | `bf16`: `flux-3-image-klein@09561231` / `-base@a83ce283` shards (11.1 GB); `int8`: BFL Comfy `flux3-image-klein[-base]-int8-convrot` (5.8 GB); `nvfp4`: BFL Comfy `flux3-image-klein[-base]-nvfp4` (5.3 GB) |
| text encoder `official`, 4B models | Qwen3-4B: `bf16` shards (8.0 GB); `fp4`: Comfy-Org `qwen_3_4b_fp4_flux2` (per-layer nvfp4 + fp8, 3.9 GB) |
| text encoder `official`, 9B models | Qwen3-8B: `bf16` shards (16.4 GB); `fp8`: Comfy-Org `qwen_3_8b_fp8mixed` (per-layer fp8 + nvfp4, 8.7 GB); `fp4`: Comfy-Org `qwen_3_8b_fp4mixed` (6.8 GB) |
| text encoder `official`, FLUX 3 | Qwen3-VL-4B: `bf16` shards (8.9 GB); `int8`: BFL Comfy `qwen3vl_4b_int8_convrot` (4.9 GB) |
| text encoder `abliterated` | the refusal-ablated community release of the same architecture, `bf16` shards (Apache-2.0): `huihui-ai/Qwen3-4B-abliterated@ee287eef`, `huihui-ai/Huihui-Qwen3-8B-abliterated-v2@7d89db76`, `huihui-ai/Huihui-Qwen3-VL-4B-Instruct-abliterated@ce72a7c2` |
| VAE `small` | `black-forest-labs/FLUX.2-small-decoder` (Apache-2.0): a complete VAE in the FLUX.2 latent space with a far cheaper decoder (1.4x faster, less VRAM) |
| prompt upsampler (FLUX 3) | a complete Qwen3.5-9B. `official`: `black-forest-labs/flux-3-image-klein-pup` `bf16` (18.8 GB), BFL Comfy INT8 ConvRot (9.8 GB) and W4A8 (6.7 GB); `abliterated`: `prithivMLmods/flux-3-image-klein-prompt-upsampler-abliterated` `bf16` (18.8 GB) |

Text encoders load truncated to the layers the pipeline reads: 28 for FLUX.2 (≈ 6.4 GB for
Qwen3-4B, ≈ 12.7 GB for Qwen3-8B in bf16), 33 for FLUX 3, as the bare Qwen3-VL text model
(FLUX 3 never feeds the encoder pixels). The abliterated encoders go through the same loader;
with them the conditioning no longer collapses on content the instruct model declines to
describe.

The transformer and text encoder options are independent of each other. What the usual
pairings need:

| model | `--model-precision` | text encoder | free VRAM in GiB: `resident` / `staged` / `streamed` | license |
|---|---|---|---|---|
| `flux2-klein[-base]-4b` | `bf16` | `bf16` (the default) | 18.4 / 9.6 / 3.7 | Apache-2.0 |
| | `bf16` | `fp4` | 15.4 / 9.6 / 3.7 | |
| `flux2-klein[-base]-9b` | `bf16` | `bf16` (the default) | 33.3 / 19.3 / 4.7 | FLUX Non-Commercial |
| | `bf16` | `fp8` | 29.4 / 19.3 / 4.7 | |
| | `bf16` | `fp4` | 27.6 / 19.3 / 4.7 | |
| `flux3-klein[-base]` | `bf16` | `bf16` (the default) | 25.6 / 12.5 / 3.1 | FLUX Kommunity |
| | `int8` | `int8` | 17.5 / 7.5 / 2.9 | |
| | `int8` | `abliterated` (`bf16`) | 20.6 / 8.7 / 2.9 | |
| | `nvfp4` | `int8` | 17.0 / 7.0 / 3.1 | |

The VRAM column is what a 1K request with the model's own VAE and no prompt upsampler needs
free under each `--memory-plan` level, derived from the per-component declarations (see
[Generate](#generate)). A model's `memory` table in the manifest states it for the default
options; any other combination is admitted against the same declarations when the engine
starts. `resident` counts the VAE decoding the canvas whole (it tiles only
when the device cannot hold the frame at all); `streamed` additionally wants the
transformer's blocks in host RAM
(10.9 GiB for 4B, 20.3 for 9B, 13.8 for FLUX 3 `bf16`, about 9 for its quantized files); with
less they are read from disk every step. A 24 GB card runs the 9B models `staged`.

Quantized files load through the shared `modoforge_runtime_common.comfy_quant` loader into
comfy-kitchen `QuantizedTensor` weights. INT8 ConvRot has native kernels on Ampere and
newer, fp8 on Ada and newer, NVFP4 on Blackwell; elsewhere those linears dequantize per
matmul at the same memory footprint. `doctor` prints which formats run natively. LoRAs load
on every precision; concept LoRAs register through `loras add` like any other adapter.

### Downloading

```bash
export HF_TOKEN=...   # gated: FLUX.2 9B, FLUX 3 Klein and its Comfy files, Qwen3-4B-abliterated (accept the licenses first)
bin/models-pull --model flux2-klein-4b                                    # the default options
bin/models-pull --model flux3-klein --model-precision int8 --text-encoder-precision int8
bin/models-pull --model flux2-klein-4b --vae-decoder small                # adds the small decoder
bin/models-pull --model flux3-klein --prompt-enhancer official            # adds the INT8 prompt upsampler
bin/models-pull --component text_encoder-qwen3-4b-fp4                     # one component by id
```

`--model` pulls the components its options select and skips the ones already complete, so a
second precision or encoder only downloads its own files. Quantized components pull their
comfy-kitchen weight file from the Comfy repository and the model config (plus, for FLUX 3
encoders, the processor files) from the official one. A failed download of a gated component
says that its license has to be accepted.

## Canvas

`--width/--height` (multiples of 16) win; otherwise `--aspect-ratio` picks a preset at
`--resolution-tier` (`1K` = 1024 side, the native scale; `2K` = 2048 side). Edits without an
explicit size follow the first reference image; references above one megapixel are resized
by the pipeline.

## Layout boxes (FLUX 3)

`--box` takes a JSON object per element: `{"id": "fox", "desc": "a red fox", "bbox": [top,
left, bottom, right]}` in 0–1 for text-to-image, or `{"id", "desc", "from": "target" |
"ref_image_N", "src_bbox", "tgt_bbox"}` for edits (up to 16). Boxes are written into the
caption's element table by the prompt upsampler, so they require `--prompt-enhancer official`
or `abliterated`.

## LoRAs

LoRAs are managed assets addressed by id, never by path:

```bash
bin/loras add --id my-style --repo org/repo --revision <sha> --filename style.safetensors --category style --workflow flux2-klein-4b --pull
bin/loras import --id brand --file /abs/brand.safetensors --category concept --workflow flux3-klein
bin/loras list
bin/loras inspect --id brand
```

Workflows are `flux2-klein-4b`, `flux2-klein-9b` and `flux3-klein`. Key-layout conversion is
left to diffusers; the runtime classifies targets (attention, MLP, embedders, text encoder)
and rejects text-encoder adapters. Up to four composable LoRAs stack per request as
`--lora id[:scale]`.

## Prompt upsampling (FLUX 3)

`--prompt-enhancer official|abliterated` adds the prompt upsampler as the first component of
a `flux3-*` model: it comes onto the device for the caption (idle components give room), expands
the request into the detailed caption FLUX 3 was trained on (text-to-image or edit form,
with the box table when `--box` is given) and gives the room back to sampling. The caption
is returned as `caption`. `off` (default) passes the prompt as a finished caption.
`--prompt-enhancer-precision` picks the official upsampler's weights: `int8` (the default),
`w4a8` or `bf16`; the abliterated one is `bf16`.
An upsampler generates token by token and so only runs whole: it needs 21.3 GiB of free
VRAM (`bf16`), 13.5 GiB (`int8`) or 10.7 GiB (`w4a8`) whatever the memory
plan, and a server whose device has less fails at startup.

## Generate

The inference runtime requires Python 3.12 and installs `transformers==5.26.0`, `huggingface-hub==2.5.0`, and `diffusers==0.43.0`.

```bash
bin/generate --model flux2-klein-4b \
  --prompt 'A neon shop sign that reads "FLUX", rainy night' \
  --aspect-ratio 16:9 --seed 42 --output /abs/out.png

bin/generate --model flux3-klein-base --text-encoder abliterated \
  --prompt "Move the lamp to the left of the sofa" --reference /abs/room.png \
  --negative-prompt "blurry" --guidance-scale 3.5 --num-inference-steps 40 \
  --prompt-enhancer abliterated --output /abs/edit.png
```

`--memory-plan` and the component options are hardware/startup policies (startup-only in the
server). The result and the server's load options report the options as completed and the
`components` they selected.

`--memory-plan` bounds how the selected components share the device. Loading only binds each
component to its weight files, bf16 shards and quantized files alike; a component reaches
the device when the pipeline first runs it, and idle ones give room back (last blocks
first) when a later phase needs it. The levels name what a placement amounts to: `resident`
(everything stays loaded), `staged` (every component takes the device whole, phase by phase)
and `streamed` (a block stack, the text encoder's layers or the transformer's blocks, runs
with part of its blocks streamed from the checkpoint). `auto` degrades as far as the device
needs and reports the level it reached; a named level forbids anything slower.

The manifest declares for every weight component the levels it can run at and what it occupies
once loaded (`memory_plans`, `memory`: trunk, block count, largest block and all blocks of a
stack, or the whole size of a component that never streams), and each model's `memory` table
is derived from those declarations for its default options. A plan the device cannot hold fails with
`memory_plan_unfit` before anything is loaded: at startup for a default request, and at the
start of any request whose canvas or reference images need more. Placement is sized per
request: denoising and decoding activations are estimated from the canvas and its reference
images, and a canvas whose decode does not fit the device is decoded in the largest tiles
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
what each level of the two default models needs beside them.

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
bin/server run --model flux3-klein --lora my-style \
  --state-file /tmp/flux.json --parent-pid $$ --transport tcp
```

Protocol `image-generation-v1`: `POST /v1/image/generations`, `GET`/`DELETE`
`/v1/image/generations/{id}`. Composable LoRAs are preloaded at startup; requests may
re-weight them but cannot add new ids. Concurrency is 1.

# image-generation-minimax-h3 runtime

[中文](README.zh-CN.md)

## Overview

Standalone MiniMax-H3-Image text-to-image and image editing runtime on the diffusers 0.43
`MiniMaxH3Image` modular pipeline. One provider (`minimax-h3-image`) serves both models, the
official network and its pruned form.

The checkpoint is distilled twice over: guidance is in the weights and sampling runs a fixed
six-step grid with one output head per step. Neither model takes a negative prompt, a guidance scale
or a step count; the CLI has no such flags and the server rejects requests that carry them.

Both models support text-to-image and editing with up to 16 ordered reference images
(`--reference`, repeatable). The prompt is passed to the model as written and names the
references in order as `<Picture 1>`, `<Picture 2>`, ...

## Models and weights

`--model` names the network. The weight files that run it are components, chosen by the
component options; each may be left out:

| model | network | `--model-precision` | `--text-encoder-precision` |
|---|---|---|---|
| `minimax-h3-image` | MiniMaxAI's official transformer | `bf16` | `bf16` when omitted; `int8`, `nvfp4` |
| `minimax-h3-image-pruned` (default) | Comfy-Org's pruned transformer in AdaLN curve form | `w4a8` when omitted; `int8`, `bf16` | `int8` when omitted; `bf16`, `nvfp4` |

An omitted option takes the model's first choice, and each model lists its own: the official
network is the reference, so its conditioner defaults to the official bf16 shards as well. The
manifest states this per model: `component_options` maps the option values to component ids,
`components` lists what every choice uses (VAE, tokenizer, processor, scheduler, pipeline index
and the conditioner's config), and `supported_components` holds each component's files, size,
license, quantization and memory. `models list` reports each component's `downloaded` state, and
a model as downloaded once one choice of every option is complete.

| component | source |
|---|---|
| transformer, official `bf16` | `MiniMaxAI/MiniMax-H3-Image@5f904730` diffusers shards (66.3 GB) |
| transformer, pruned | `Comfy-Org/MiniMax-H3-Image@0bb149f5` single files: `bf16` (40.2 GB), `int8_convrot` (21.0 GB), `w4a8` (12.5 GB) |
| conditioner (Qwen3-VL-32B, read at layer 50) | official `bf16` shards (66.7 GB); Comfy-Org `int8_convrot` (27.1 GB) and `nvfp4_awq` (15.7 GB) |

The transformer and conditioner options are independent of each other. What the usual pairings
need:

| model | `--model-precision` | `--text-encoder-precision` | for | download | free VRAM (GiB): `resident` / `staged` / `streamed` |
|---|---|---|---|---|---|
| `minimax-h3-image` | `bf16` | `bf16` | reference quality, datacenter GPUs | 135.3 GB | 114.1 / 64.7 / 6.9 |
| `minimax-h3-image-pruned` | `bf16` | `bf16` | the pruned reference, workstation GPUs | 109.2 GB | 89.8 / 49.7 / 6.1 |
| `minimax-h3-image-pruned` | `int8` | `int8` | consumer GPUs, quality | 50.4 GB | 49.2 / 27.0 / 5.2 |
| `minimax-h3-image-pruned` | `w4a8` | `int8` | consumer GPUs, the default | 41.9 GB | 41.3 / 27.0 / 5.2 |
| `minimax-h3-image-pruned` | `w4a8` | `nvfp4` | consumer GPUs, the smallest download | 30.5 GB | 31.4 / 17.1 / 4.8 |

The VRAM column is what a 2K text-to-image request needs free at every `--memory-plan` level,
derived from the component declarations (see [Generate](#generate)). A model's `memory` table in
the manifest states it for the default options; any other combination is admitted against the
same declarations when the engine starts. `streamed` also wants host RAM for the transformer's
blocks (60 GiB for the official `bf16`, 36 GiB for the pruned `bf16`, 18 GiB for `int8`, 10 GiB
for `w4a8`); without it they are read from disk at every step.

The pruned transformers are Comfy-Org's single files in ComfyUI layout (a `comfy_quant` descriptor next
to each quantized weight), run by comfy-kitchen kernels. They hold the transformer in AdaLN curve
form: the time embedder is a sampled low-rank table and every AdaLN projection is pre-composed
with it. INT8 and W4A8 have native kernels from Ampere (sm80) on; the NVFP4 conditioner is
flagged weight-only and dequantizes inside every matmul, so any GPU runs it (`doctor` prints
which formats are native on this machine).

The conditioner, its tokenizer and its processor are the files MiniMax-H3 (video) publishes, byte
for byte, and are declared from the pins `video-generation-minimax-h3` uses
(`MiniMaxAI/MiniMax-H3@42ed227e`, `Comfy-Org/MiniMax-H3@54472221`). When that runtime's model
domain already holds one of these files, `models pull` links it (a hard link on the same
filesystem, a symbolic link otherwise) instead of downloading it again.

```bash
bin/models-pull --model minimax-h3-image-pruned                                 # the default options
bin/models-pull --model minimax-h3-image-pruned --text-encoder-precision nvfp4  # adds the NVFP4 conditioner only
bin/models-pull --model minimax-h3-image                                        # the official network and conditioner
bin/models-pull --component transformer-comfy-int8                              # one component by id
```

`--model` pulls the components its options select and skips the ones already complete, so a
second precision only downloads its own files.

The transformer, VAE and pipeline configs are released under the MiniMax-H3-Image Community
License, the conditioner files under the MiniMax-H3 Community License; each component lists its
license. The MiniMax-H3-Image license is territorial and conditional: it does not
cover the European Union, the United Kingdom, South Korea or the United States; annual revenue
above USD 1 million, or offering the model as a hosted service, needs MiniMax's prior written
authorization; commercial products display "MiniMax-H3-Image" in their user interface. The
license text is authoritative.

## Canvas

`--width/--height` (multiples of 32, at most 20 megapixels) win; otherwise `--aspect-ratio` picks
a preset at `--resolution-tier`: `2K` (about 4 megapixels, the default) or `4K` (MiniMax's
16-megapixel sizes, 4096x4096 to 6272x2688). An edit without a size takes the aspect ratio of
its first reference image at the tier's area.

The model generates at 4 megapixels or more: a smaller size is denoised on a 4-megapixel canvas
of the same ratio and scaled back, so it costs what 2K costs. Reference images keep their own
size once their short edge is within 1024-2048 pixels and are scaled to the nearer bound
otherwise.

## LoRAs

LoRAs are managed assets addressed by id, never by path:

```bash
bin/loras add --id my-style --repo org/repo --revision <sha> --filename style.safetensors --category style --workflow image --pull
bin/loras import --id brand --file /abs/brand.safetensors --category character --workflow image
bin/loras list
bin/loras inspect --id brand
```

diffusers PEFT keys and ComfyUI keys (`diffusion_model.blocks.N...`) are both accepted and
loaded through the transformer's adapter API. Attention and MLP adapters run on both models
(on a quantized component the comfy-kitchen weights stay as the PEFT base layer); adapters on the
time embedder or the AdaLN projections need `minimax-h3-image`, because the pruned model
holds those in curve form; adapters on the output heads are rejected. Up to four composable LoRAs
stack per request as `--lora id[:scale]`.

## Generate

The inference runtime requires Python 3.12 and installs `transformers==5.26.0`, `huggingface-hub==2.5.0`, and `diffusers==0.43.0`.

```bash
bin/generate --prompt 'A neon shop sign that reads "MINIMAX", rainy night' \
  --aspect-ratio 16:9 --resolution-tier 4K --seed 42 --output /abs/out.png

bin/generate --model minimax-h3-image-pruned --model-precision int8 \
  --prompt "Put the person of <Picture 1> on the beach of <Picture 2>" \
  --reference /abs/person.png --reference /abs/beach.png --output /abs/edit.png
```

`--memory-plan` and `--attention-backend` are hardware policies and the component options decide
the weights; all of them are startup-only in the server (load options `memory_plan`,
`attention_backend`, `model_precision`, `text_encoder_precision`). The result of a generation and
the server's load options report the completed options and the component ids behind them.

`--memory-plan` bounds how the components share the device. Loading only binds each
component to its weight files, official bf16 shards and quantized files alike; a component
reaches the device when the pipeline first runs it, and idle ones give room back (last blocks
first) when a later phase needs it. The levels name what a placement amounts to: `resident`
(everything stays loaded), `staged` (every component takes the device whole, phase by phase) and
`streamed` (a block stack, the conditioner's layers or the transformer's blocks, runs with part
of its blocks streamed from the checkpoint). `auto` degrades as far as the device needs and
reports the level it reached; a named level forbids anything slower.

The manifest declares for every weight component the levels it can run at and what it occupies
once loaded (`memory_plans`, `memory`), and each model's `memory` table is derived from those
declarations for its default options. A plan the device cannot hold fails with `memory_plan_unfit` before anything is
loaded: at startup for a default request, and at the start of any request whose canvas or
references need more. Placement is sized per request: denoising is estimated from the canvas and
every reference image, encoding from the references the conditioner reads, decoding from the
canvas. The VAE always works in 256-pixel tiles, as the released pipeline does. Host RAM too
small for a streamed transformer's blocks does not fail the request; it is reported in the
result's `warnings`. Estimates can fall short: a request that runs out of device memory is run
again from its start, up to twice, with the component that ran out admitted on more. The
shortfall is logged and up to 1 GiB of it kept for later requests; the request fails with
`out_of_memory` only when the device cannot hold it then either.

The device budget is the VRAM free at startup, probed again per request; on WDDM drivers
(Windows, WSL2), which page VRAM to host RAM instead of failing, the allocator is capped at it.
`--shared-gpu-memory <size>` (`8G`, `512M`; load option `shared_gpu_memory` in the server) lets
such a driver lend the run host RAM: a request the device budget cannot hold is admitted against
the budget plus this amount, and whatever overflows into it runs far slower. `doctor` prints the
budgets and what each level of the default model needs beside them.

`scripts/validate_memory_manifest.py` (run with the runtime's Python) compares the declared
sizes with the downloaded weight files, header by header; `--print` emits them in the form the
manifest declares, `--activations` runs a default request and compares each phase's measured
growth with its estimate. Loading itself refuses weights that depart from their declaration.

## Server

```bash
bin/server run --model minimax-h3-image-pruned --lora my-style \
  --state-file /tmp/minimax-h3-image.json --parent-pid $$ --transport tcp
```

Protocol `image-generation-v1`: `POST /v1/image/generations`, `GET`/`DELETE`
`/v1/image/generations/{id}`. Composable LoRAs are preloaded at startup; requests may re-weight
them but cannot add new ids. Concurrency is 1.

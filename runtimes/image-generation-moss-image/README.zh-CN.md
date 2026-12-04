# image-generation-moss-image runtime

[English](README.md)

## 概述

MOSS-Image（OpenMOSS，Apache-2.0）文生图的独立 runtime：5B 单流 DiT + Qwen3.5-9B 文本编码器 +
FLUX.2 VAE，中英文字渲染和 JSON 布局控制能力强。上游 `pipeline_moss_image.py` 已 vendor 到
`providers/moss_pipeline.py`，运行时不启用 `trust_remote_code`。

单一 provider（`moss-image`）服务两个 model：`moss-image-base` 与 `moss-image-sft`（默认）。两者共用采样合同：Flow-matching Euler、
50 步、CFG 3.0、shift 5、负分支跳过第 22 个 block。

## Model 与权重

`--model` 指定网络。实际加载的权重文件是组件，由组件选项决定；每个选项都可以省略：

| 选项 | 取值 | 省略时 |
|---|---|---|
| `--model-precision` | `int8`、`bf16` | `int8` |
| `--text-encoder` | `official`、`heretic` | `official` |
| `--text-encoder-precision` | `int8`、`bf16`；`official` 另有 `w4a8` | `int8` |

省略的选项取该 model 下与前面选项相容的第一个候选，后面的选项不会改变前面的选项：`--text-encoder heretic --text-encoder-precision w4a8` 会报错，因为 Heretic 编码器没有 4-bit 文件。manifest 按 model 声明这些关系：`component_options` 是选项取值到组件 id 的映射，`components` 是任何选择都会用到的组件（`tokenizer`、`vae`、`scheduler`），`supported_components` 记录每个组件的文件、大小、许可、量化方案和内存。所有组件都是已发布的制品，无需本地构建。`models list` 报告每个组件的 `downloaded` 状态；每个选项都至少有一个候选齐全时，model 才报告已下载。

| 组件 | 来源 |
|---|---|
| transformer `bf16` | `MOSS-Image-Base` / `MOSS-Image-SFT` 官方 diffusers 导出（10.2 GB） |
| transformer `int8` | Comfy-Org `moss_image_*_int8_convrot`（5.4 GB） |
| 文本编码器 `official` | Qwen3.5-9B：Comfy-Org `qwen3.5_9b_bf16`（19.3 GB）、`qwen3.5_9b_int8_convrot`（9.7 GB）、`qwen3.5_9b_w4a8_gptq`（7.3 GB） |
| 文本编码器 `heretic` | `pottokao/MOSS-Image-Text-Encoder-Heretic`（去拒绝的 Qwen3.5-9B，Apache-2.0）：bf16 分片与 INT8 ConvRot |

transformer 与文本编码器的选项互相独立。常用搭配的需求：

| `--model-precision` | `--text-encoder-precision` | 下载量 | 所需空闲显存（GiB）：`resident` / `staged` / `streamed` | 开启 `--prompt-enhancer on` 时 |
|---|---|---|---|---|
| `bf16` | `bf16` | ≈30 GB | 31.9 / 17.4 / 5.3 | 33.8 / 21.3 / 21.3 |
| `int8` | `int8`（默认） | ≈15 GB | 20.7 / 10.6 / 4.5 | 21.7 / 13.5 / 13.5 |
| `int8` | `w4a8` | ≈13 GB | 18.3 / 8.1 / 4.7 | 19.2 / 11.1 / 11.1 |

显存两列由 manifest 中各组件的声明推导：1M 请求在每个 `--memory-plan` 级别下需要的空闲显存。model 的 `memory` 表给出默认选项下的数值，其他组合在引擎启动时按同一批声明核算。`resident` 按 VAE 整幅解码计（只有设备完全放不下整幅时才分块）。`streamed` 还希望主存放得下 transformer 的块（`bf16` 12.9 GiB，`int8` 8.4 GiB），放不下时每步从磁盘读取。

所有 transformer 与文本编码器（含 bf16 分片）都经由共享的 `modoforge_runtime_common.comfy_quant` 加载器：
先按 safetensors header 定显存预算再读张量，Comfy-Org 的量化文件（INT8 ConvRot、带 Lloyd-Max 码本的分组 W4A8）
装成 comfy-kitchen `QuantizedTensor` 权重，两个块栈都可以每次前向从检查点流式读入。INT8 / W4A8 内核需要
comfy-kitchen 的 CUDA 后端（cu130 torch）和 Ampere 及以上 GPU，`doctor` 会报告哪些格式是原生的。所有精度都接受
LoRA：PEFT 把量化权重保留为 base layer，adapter 以 bf16 叠加。

所有文本编码器组件都是完整的 Qwen3.5-9B（含 `lm_head`），同一份权重兼作 prompt enhancer。固定
revision：`OpenMOSS-Team/MOSS-Image-SFT` `f972bd4b`、`MOSS-Image-Base` `85975793`、
`Comfy-Org/MOSS-Image` `2929efe3`、Heretic `9f4a2b40`。

```bash
bin/models-pull --model moss-image-sft                                  # 默认选项
bin/models-pull --model moss-image-sft --text-encoder-precision w4a8    # 只多下载 4-bit 编码器
bin/models-pull --model moss-image-base --model-precision bf16 --text-encoder heretic --text-encoder-precision bf16
bin/models-pull --component text_encoder-heretic-int8                   # 按 id 拉取单个组件
```

`--model` 拉取其选项选中的组件并跳过已齐全的，所以换一种精度或编码器只会下载它自己的文件。

## 画布

尺寸必须是 16 的倍数，总像素在 0.25–4 MP 之间。`--width/--height` 优先；否则按 `--aspect-ratio` 在
`--resolution-tier`（`1M` ≈ 1024²、`1.5M`、`2M`）取预设，默认 1024×1024。layout 草稿会把画布固定为
自己的尺寸。

## 提示词与布局

prompt 可以是自然语言、标签序列，或编译好的 layout JSON 对象（`summary` + 扁平 `items`，bbox 为相对
画布中心的 `[y_min, x_min, y_max, x_max]`，`bbox_coord_space: abs_centralized`，`bbox_format: yxyx`）。
`--layout FILE` 接受该编译形式，或官方 prompt-enhancer skill 使用的像素草稿（`width`/`height`，
左上角原点的 `[x_min, y_min, x_max, y_max]`，`abs`/`xyxy`）；草稿会被编译成模型提示词并固定画布。
`--prompt` 与 `--layout` 二选一。

推荐负面提示：`nsfw, worst quality, bad anatomy, watermark, jpeg artifact`。

## Prompt enhancer

`--prompt-enhancer on` 把文本编码器组件按 `Qwen3_5ForConditionalGeneration` 加载（同一权重加
`lm_head`），把简短想法扩写成 MOSS-Image 训练所用的详细 caption 后再采样；结果中以 `caption` 返回。
layout JSON 不会被改写。`off`（默认）原样使用 prompt。选择 `--text-encoder heretic` 时 enhancer 运行在 Heretic 权重上。

## 引导

`--guidance-scale`（默认 3.0，推荐 3–6；1 关闭引导与负面提示）、`--uncond-skip-layers`（默认 `22`；
负分支跳过的 block 索引，逗号分隔，`none` 关闭）、可选正分支 skip-layer guidance：
`--slg-layers 24 --slg-scale 3`。

## LoRA

LoRA 以 id 管理，不按路径传入。目录内置一条：

| id | 角色 | 说明 |
|---|---|---|
| `nsfw-uncensored` | composable / concept | `axiomofmind/Moss-image-nsfw-uncensored-lora` rank-16 PEFT 适配器，触发词 `moss_xvstyle`，默认 scale 0.8（0.7–0.9），标签 `adult`；不会自动下载 |

```bash
bin/loras pull --id nsfw-uncensored
bin/loras add --id my-style --repo org/repo --revision <sha> --filename style.safetensors --category style --workflow sft --workflow base --pull
```

PEFT（`transformer.layers.N.proj.q.lora_A.weight`）与 ComfyUI（`diffusion_model.…lora_down`）布局会被
转换到 diffusers 适配器 API；kohya 命名和融合 `qkv` 的适配器会被拒绝。每次请求最多叠加 4 个
composable LoRA（`--lora id[:scale]`）。

## 生成

推理环境要求 Python 3.12，安装时固定使用 `transformers==5.26.0`、`huggingface-hub==2.5.0` 和 `diffusers==0.43.0`。

```bash
bin/generate --model moss-image-sft \
  --prompt '冰箱门上贴着一张便利贴，手写中文："记得买牛奶和鸡蛋！"' \
  --negative-prompt "worst quality, bad anatomy" --aspect-ratio 3:4 --resolution-tier 1.5M \
  --seed 42 --output /abs/out.png

bin/generate --model moss-image-sft --layout /abs/poster-draft.json --output /abs/poster.png
bin/generate --model moss-image-base --model-precision bf16 --text-encoder-precision bf16 --prompt "a fox" --output /abs/fox.png
```

`--memory-plan` 与 `--prompt-enhancer` 是启动策略，组件选项决定权重；它们在 server 中都只在启动时生效（load option 为 `memory_plan`、`prompt_enhancer`、`model_precision`、`text_encoder`、`text_encoder_precision`）。生成结果和 server 的 load options 都会报告补全后的选项以及对应的组件 id。
加载只把各组件绑定到权重文件；组件在管线第一次用到它时才进入显存，后续阶段需要空间时，空闲组件让出（先让末尾的块）。三个级别描述一次驻留的结果：`resident`（全部常驻）、`staged`（每个组件在自己的阶段整体占用显存）、`streamed`（某个块栈——文本编码器的层或 transformer 的块——有一部分块从检查点流式读取）。`auto` 按设备需要逐级退让，并如实报告达到的级别；显式指定某一级即禁止更慢的方式。
`--prompt-enhancer on` 时文本模型要逐 token 生成，只能整体运行：提示词阶段由它占用显存，之后把空间让给 transformer。

manifest 为每个权重组件声明它支持的级别和加载后的占用（`memory_plans`、`memory`：块栈记录主干、块数、最大单块与全部块，不可流式的组件记录完整大小；文本编码器兼作增强器时的占用单独声明），各 model 的 `memory` 表由这些声明按其默认选项推导。设备放不下所选模式时，在加载任何权重之前以 `memory_plan_unfit` 报错：启动时按默认请求核算，之后每个请求开始时按其画幅再核算一次。驻留按每次请求核算：去噪与解码的激活显存按画幅估算，整幅解码装不下时改用装得下的最大分块解码。主存放不下流式 transformer 的块不会使请求失败，而是写入结果的 `warnings`。估算可能偏低：运行中显存耗尽的请求会从头重跑，最多两次，耗尽显存的组件按更高的估算准入，整幅解码时耗尽的 VAE 改用分块解码；缺口写入日志，其中至多 1 GiB 保留给之后的请求，仍放不下才以 `out_of_memory` 失败。

显存预算取启动时的空闲显存，每次请求重新探测；WDDM 驱动（Windows、WSL2）在显存不足时不报错而是换页到主存，因此在这类环境下会把分配器上限设为该预算。主存预算取可用内存（计入 cgroup 限额）：流式 transformer 每步都要重读的块在预算内留在主存，其余权重需要时再从检查点读取。server 在就绪前先加载 transformer，并在 load options 中列出规划的驻留结果；`doctor` 会打印这两个预算，以及默认 model 各级别的需求与之对比的结果。

`--shared-gpu-memory <大小>`（`8G`、`8GB`、`512M`、`512MB`；server 中对应 load option `shared_gpu_memory`）声明 WDDM 驱动可以借给本次运行的主存量（Windows 的“共享 GPU 内存”），其他环境传入会直接报错。设备预算放不下的请求改按“预算 + 该值”准入，而不是以 `memory_plan_unfit` 拒绝；分配器上限同步抬高（torch 的上限不能超过显卡自身显存，超过后只由驱动约束）。驱动把显存占满之后才分配的内容放进主存，之后不再迁回，无论先前的分配是否空闲，所以这个参数换来的是“能跑”而不是速度：组件仍按设备预算轮换和流式，溢出的部分会慢一个数量级；某个组件需要的显存超过设备预算、或实际占用超过准入额度时，会写入结果的 `warnings`。借出的内存来自 Windows 宿主机，WSL 内测得的主存预算看不到这部分，需要自行留出余量。

`scripts/validate_memory_manifest.py`（用 runtime 自己的 Python 运行）逐个读取已下载权重的文件头，校验声明的占用是否准确；`--print` 按 manifest 的声明形式输出实测值，`--activations` 跑一次默认请求并把各阶段实测的显存增长与估算对比。加载时也会拒绝与声明不符的权重。

## Server

```bash
bin/server run --model moss-image-sft --lora nsfw-uncensored:0.8 \
  --state-file /tmp/moss-image.json --parent-pid $$ --transport tcp
```

协议 `image-generation-v1`：`POST /v1/image/generations`，`GET`/`DELETE`
`/v1/image/generations/{id}`。layout 提示词以 `prompt` 字符串传入；`images`（条件图）会被拒绝，
MOSS-Image 没有参考图通路。composable LoRA 在启动时预加载，请求可以调整权重但不能新增 id。并发为 1。

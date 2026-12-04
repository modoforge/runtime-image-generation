# image-generation-qwen-image runtime

[English](README.md)

## 概述

基于 diffusers `QwenImage21` modular pipeline 的 Qwen-Image 2.1 文生图与图像编辑独立 runtime。
只有一个 provider（`qwen-image-2.1`），服务两个 model；采样合同由 model 决定：

| model | 采样合同 |
|---|---|
| `qwen-image-2.1`（base） | 默认 40 步（`--num-inference-steps`），可选 CFG：`--true-cfg-scale` + `--negative-prompt`，`--cfg-start` 只在后段施加引导 |
| `qwen-image-2.1-turbo`（蒸馏，默认） | checkpoint 自带 sigma 网格固定 8 步，无引导、无负面提示词 |

两个 model 都支持文生图、最多 10 张有序条件图编辑（`--reference` 可重复），以及提示词要求透明背景时的原生 RGBA 输出（保存为 PNG 以保留 alpha）。

## Model 与权重

`--model` 指定网络。实际加载的权重文件是组件，由组件选项决定；每个选项都可以省略：

| 选项 | 取值 | 省略时 |
|---|---|---|
| `--model-precision` | `int8`、`bf16`；base 另有 `nvfp4`、`nvfp4-t3` | `int8` |
| `--text-encoder` | `official`、`heretic` | `official` |
| `--text-encoder-precision` | `int8`、`bf16`、`w4a8`；`heretic` 另有 `nvfp4` | `int8` |
| `--prompt-enhancer` | `off`、`official` | `off` |
| `--prompt-enhancer-precision` | `int8`、`w4a8` | 开启改写器后为 `int8` |

省略的选项取该 model 下与前面选项相容的第一个候选，后面的选项不会改变前面的选项：只传 `--text-encoder-precision nvfp4` 而不传 `--text-encoder heretic` 会报错，而不是悄悄换编码器。manifest 按 model 声明这些关系：`component_options` 是选项取值到组件 id 的映射，`components` 是任何选择都会用到的组件（VAE、processor、scheduler、pipeline index），`supported_components` 记录每个组件的文件、大小、许可和内存。`models list` 报告每个组件的 `downloaded` 状态；每个选项都至少有一个候选齐全时，model 才报告已下载。

| 组件 | 来源 |
|---|---|
| transformer `bf16` | `Qwen/Qwen-Image-2.1@d26bb612` / `Qwen-Image-2.1-Turbo@fc13ba19` diffusers 分片（14.2 GB） |
| transformer `int8` | `Comfy-Org/Qwen-Image-2.1@aacf31a6` `int8_convrot` 单文件（7.3 GB），base 与 turbo 都有 |
| transformer `nvfp4` / `nvfp4-t3` | `pottokao/Qwen-Image-2.1-DiT-NVFP4-ComfyUI@38cf3d16`（4.2 GB 全 NVFP4 / 5.0 GB 首尾 0-3、28-31 块保留 MXFP8），仅 base |
| 文本编码器 `official` | Qwen3-VL-8B：`bf16` 分片（17.5 GB）、Comfy-Org `int8_convrot`（9.4 GB）与 `w4a8`（6.3 GB） |
| 文本编码器 `heretic` | `pottokao/Qwen-Image-2.1-Text-Encoder-Heretic`（去拒绝版，Apache-2.0）：`bf16` 分片、`int8_convrot`、`w4a8`、`nvfp4`（6.3 GB） |

transformer 与文本编码器的选项互相独立。常用搭配的需求：

| `--model-precision` | `--text-encoder-precision` | 适用 | 所需空闲显存（GiB）：`resident` / `staged` / `streamed` |
|---|---|---|---|
| `bf16` | `bf16` | 参考质量 | 39.2 / 18.1 / 5.9 |
| `int8` | `int8` | 默认 | 25.6 / 11.0 / 4.9 |
| `int8` | `w4a8` | 4-bit 编码器中自 Ampere 起就有原生内核的一种；turbo 下占用最小的搭配 | 22.8 / 8.8 / 4.8 |
| `nvfp4` / `nvfp4-t3` | `w4a8`，或配合 `--text-encoder heretic` 用 `nvfp4` | Blackwell，仅 base | 20.0 / 8.2 / 4.8（`t3`：20.7 / 8.2 / 4.8） |

显存一列是不带提示词改写器的 1K 请求在每个 `--memory-plan` 级别下需要的空闲显存，由各组件的声明推导得出（见[生成](#生成)）。manifest 中 model 的 `memory` 表给出默认选项下的数值；其他搭配在引擎启动时按同一组声明准入。`resident` 按 VAE 整幅解码计（只有设备完全放不下整幅时才分块）；`streamed` 还希望主存放得下 transformer 的块（`bf16` 17 GiB、`int8` 10.5 GiB、NVFP4 文件约 8 GiB），放不下时每步从磁盘读取。

量化组件是 ComfyUI 布局的检查点（每个权重旁带 `comfy_quant` 描述符），由 comfy-kitchen 内核执行。INT8 与 W4A8 自 Ampere（sm80）起有原生内核；NVFP4 与 MXFP8 的原生内核需要 Blackwell（sm100/sm120），其他 GPU 上走反量化路径（`doctor` 会打印本机哪些格式是原生的）。

所有精度都接受 LoRA：PEFT 把量化权重保留为 base layer，adapter 以 bf16 叠加。

```bash
bin/models-pull --model qwen-image-2.1-turbo                               # 默认选项
bin/models-pull --model qwen-image-2.1 --model-precision nvfp4 --text-encoder heretic --text-encoder-precision nvfp4
bin/models-pull --model qwen-image-2.1-turbo --prompt-enhancer official    # 追加两个提示词改写器
bin/models-pull --component text_encoder-heretic-w4a8                      # 按 id 拉取单个组件
```

`--model` 拉取其选项选中的组件，并跳过已齐全的组件，所以换一种精度或编码器只会下载它自己的文件。

Qwen-Image 2.1 的 DiT、VAE 与 pipeline 配置遵循 Qwen Research License（仅非商用）；两个文本编码器都是 Apache-2.0：官方编码器与 `Qwen/Qwen3-VL-8B-Instruct` 逐字节一致（两个 model 共用同一份），Heretic 是它的去拒绝衍生版。每个组件都列出自己的许可。

## 画布

`--width/--height`（32 的倍数）优先；否则 `--aspect-ratio` 在 `--resolution-tier`（`1K` 边长 1024，`2K` 原生 2048）下选官方预设。编辑时未给尺寸则按最后一张条件图的比例、以该档边长推导。

## LoRA

LoRA 是按 id 寻址的受管资产，不接受路径：

```bash
bin/loras add --id my-style --repo org/repo --revision <sha> --filename style.safetensors --category style --workflow base --workflow turbo --pull
bin/loras import --id brand --file /abs/brand.safetensors --category character --workflow base
bin/loras list
bin/loras inspect --id brand
```

键布局转换交给 diffusers；runtime 只分类 target（attention、MLP、embedder、text encoder）并拒绝文本编码器 adapter。每次请求最多叠加 4 个 composable LoRA（`--lora id[:scale]`）。

## 提示词改写

`--prompt-enhancer official` 把 Comfy-Org 量化版的 `Qwen/Qwen-Image-2.1-PE-T2I`（文生图）与 `PE-I2I`（编辑）改写器作为最前面的组件，精度由 `--prompt-enhancer-precision` 指定（默认 `int8`，或 `w4a8`）；两个改写器都要在引擎启动前下载好。请求用到的那个进入显存（空闲组件让出空间），把短提示扩展成模型训练所用的长描述，随后把空间让给采样；编辑改写器读取的条件图会缩小到合计一百万像素以内；结果中的 `caption` 字段返回该描述。默认 `off` 原样传入。改写器逐 token 生成，只能整体驻留：无论哪种内存模式都需要 14.7 GiB（`int8`）或 11.9 GiB（`w4a8`）空闲显存，设备不足时 server 在启动阶段直接报错。

## 生成

推理环境要求 Python 3.12，安装时固定使用 `transformers==5.26.0`、`huggingface-hub==2.5.0` 和 `diffusers==0.43.0`。

```bash
bin/generate --model qwen-image-2.1-turbo \
  --prompt 'A neon shop sign that reads "QWEN IMAGE 2.1", rainy night' \
  --aspect-ratio 16:9 --resolution-tier 2K --seed 42 --output /abs/out.png

bin/generate --model qwen-image-2.1 --text-encoder heretic \
  --prompt "Change the background to a sunset beach" --reference /abs/input.png \
  --negative-prompt "blurry" --true-cfg-scale 3 --cfg-start 0.6 --num-inference-steps 25 \
  --output /abs/edit.png
```

`--memory-plan`、`--attention-backend` 是硬件策略，组件选项决定权重；它们在 server 中都只在启动时生效（load option 为 `memory_plan`、`model_precision`、`text_encoder` 等）。生成结果和 server 的 load options 都会报告补全后的选项以及对应的组件 id。

`--memory-plan` 限定各组件如何共用显存。加载只把各组件绑定到权重文件（官方 bf16 分片与量化文件走同一路径）；组件在管线第一次用到它时才进入显存，后续阶段需要空间时，空闲组件让出（先让末尾的块）。三个级别描述一次驻留的结果：`resident`（全部常驻）、`staged`（每个组件在自己的阶段整体占用显存）、`streamed`（某个块栈——文本编码器的层或 transformer 的块——有一部分块从检查点流式读取）。`auto` 按设备需要逐级退让，并如实报告达到的级别；显式指定某一级即禁止更慢的方式。

manifest 为每个权重组件声明它支持的级别和加载后的占用（`memory_plans`、`memory`：块栈记录主干、块数、最大单块与全部块，不可流式的组件记录完整大小），各 model 的 `memory` 表由这些声明按其默认选项推导。设备放不下所选模式时，在加载任何权重之前以 `memory_plan_unfit` 报错：启动时按默认请求核算，之后每个请求开始时按其画幅和条件图再核算一次。驻留按每次请求核算：编码、去噪与解码的激活显存按画幅和条件图估算，整幅解码装不下时改用装得下的最大分块解码。主存放不下流式 transformer 的块不会使请求失败，而是写入结果的 `warnings`。估算可能偏低：运行中显存耗尽的请求会从头重跑，最多两次，耗尽显存的组件按更高的估算准入，整幅解码时耗尽的 VAE 改用分块解码；缺口写入日志，其中至多 1 GiB 保留给之后的请求，仍放不下才以 `out_of_memory` 失败。

显存预算取启动时的空闲显存，每次请求重新探测；WDDM 驱动（Windows、WSL2）在显存不足时不报错而是换页到主存，因此在这类环境下会把分配器上限设为该预算。主存预算取可用内存（计入 cgroup 限额）：流式 transformer 每步都要重读的块在预算内留在主存，其余权重需要时再从检查点读取。server 在就绪前先加载 transformer，并在 load options 中列出规划的驻留结果；`doctor` 会打印这两个预算，以及默认 model 各级别的需求与之对比的结果。

`--shared-gpu-memory <大小>`（`8G`、`8GB`、`512M`、`512MB`；server 中对应 load option `shared_gpu_memory`）声明 WDDM 驱动可以借给本次运行的主存量（Windows 的“共享 GPU 内存”），其他环境传入会直接报错。设备预算放不下的请求改按“预算 + 该值”准入，而不是以 `memory_plan_unfit` 拒绝；分配器上限同步抬高（torch 的上限不能超过显卡自身显存，超过后只由驱动约束）。驱动把显存占满之后才分配的内容放进主存，之后不再迁回，无论先前的分配是否空闲，所以这个参数换来的是“能跑”而不是速度：组件仍按设备预算轮换和流式，溢出的部分会慢一个数量级；某个组件需要的显存超过设备预算、或实际占用超过准入额度时，会写入结果的 `warnings`。借出的内存来自 Windows 宿主机，WSL 内测得的主存预算看不到这部分，需要自行留出余量。

`scripts/validate_memory_manifest.py`（用 runtime 自己的 Python 运行）逐个读取已下载权重的文件头，校验声明的占用是否准确；`--print` 按 manifest 的声明形式输出实测值，`--activations` 跑一次默认请求并把各阶段实测的显存增长与估算对比。加载时也会拒绝与声明不符的权重。

## Server

```bash
bin/server run --model qwen-image-2.1-turbo --lora my-style \
  --state-file /tmp/qwen-image.json --parent-pid $$ --transport tcp
```

协议 `image-generation-v1`：`POST /v1/image/generations`，`GET`/`DELETE` `/v1/image/generations/{id}`。composable LoRA 在启动时预加载，请求可改权重但不能新增 id。并发为 1。

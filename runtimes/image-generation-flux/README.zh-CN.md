# image-generation-flux runtime

[English](README.md)

## 概述

Black Forest Labs FLUX.2 [klein] 与 FLUX 3 Image Klein 的独立文生图 / 图像编辑 runtime。
单个 provider（`flux`）服务全部模型；模型决定引擎族与采样合同：

| 模型 | 引擎 | 采样合同 |
|---|---|---|
| `flux2-klein-4b`、`flux2-klein-9b`（蒸馏） | diffusers `Flux2KleinPipeline` | 固定 4 步，无 guidance，无负面提示 |
| `flux2-klein-base-4b`、`flux2-klein-base-9b` | diffusers `Flux2KleinPipeline` | 默认 50 步，`--guidance-scale`（默认 4.0），负面提示固定为空 |
| `flux3-klein`（flow-map 蒸馏） | diffusers FLUX 3 modular pipeline | 默认 16 步，接受 4–16 步，无 guidance，无负面提示 |
| `flux3-klein-base` | diffusers FLUX 3 modular pipeline | 默认 50 步，`--guidance-scale`（默认 3.5）+ `--negative-prompt` |

两族都支持文生图，以及最多 10 张有序参考图（`--reference` 可重复）的编辑 / 合成。
FLUX 3 额外支持布局框（`--box`）与 prompt upsampler；每个模型的 `capabilities`
（`layout_boxes`、`negative_prompt`）与 `component_options` 告诉调用方它接受什么。不支持 FLUX.1 与 FLUX.2 [dev]。
默认模型为 `flux2-klein-4b`（FLUX 3 族默认 `flux3-klein`）。

## 模型与权重

`--model` 指定网络。运行它的权重文件是组件，由组件选项选择，每个选项都可以省略：

| 选项 | `flux2-klein[-base]-4b` | `flux2-klein[-base]-9b` | `flux3-klein[-base]` | 省略时 |
|---|---|---|---|---|
| `--model-precision` | `bf16` | `bf16` | `bf16`、`int8`、`nvfp4` | `bf16` |
| `--text-encoder` | `official`、`abliterated` | `official`、`abliterated` | `official`、`abliterated` | `official` |
| `--text-encoder-precision` | `bf16`、`fp4` | `bf16`、`fp8`、`fp4` | `bf16`、`int8` | `bf16` |
| `--vae-decoder` | `full`、`small` | `full`、`small` | `full` | `full` |
| `--prompt-enhancer` | `off` | `off` | `off`、`official`、`abliterated` | `off` |
| `--prompt-enhancer-precision` | | | `int8`、`w4a8`、`bf16` | enhancer 为 `official` 时取 `int8` |

省略的选项取模型中与前面选项相容的第一个选择，后面的选项不会改变前面的选项。abliterated 的文本编码器和
prompt upsampler 只有 `bf16`，所以 `--text-encoder abliterated --text-encoder-precision int8` 会报错，而不是
换一个编码器；模型不提供的取值同样报错，例如对 `flux2-*` 模型传 `--prompt-enhancer official`。manifest 按模型
声明这些关系：`component_options` 把选项取值映射到组件 id，`components` 列出每种选择都要用到的组件
（tokenizer、scheduler、pipeline index），`supported_components` 记录每个组件的文件、大小、许可、内存占用，以及
其仓库是否 `gated`。`models list` 报告每个组件的 `downloaded` 状态；每个选项都有一个选择完整时，模型即为已下载。

所有组件都是已发布文件，没有本地构建：

| 组件 | 来源 |
|---|---|
| transformer，FLUX.2 | 只有 `bf16`（FLUX.2 [klein] 没有已发布的量化 DiT）：`FLUX.2-klein-4B@e7b7dc27` / `-base-4B@a3b4f484`（7.8 GB），`FLUX.2-klein-9B@92196c8e` / `-base-9B@32773329`（18.2 GB） |
| transformer，FLUX 3 | `bf16`：`flux-3-image-klein@09561231` / `-base@a83ce283` 分片（11.1 GB）；`int8`：BFL Comfy `flux3-image-klein[-base]-int8-convrot`（5.8 GB）；`nvfp4`：BFL Comfy `flux3-image-klein[-base]-nvfp4`（5.3 GB） |
| 文本编码器 `official`，4B 模型 | Qwen3-4B：`bf16` 分片（8.0 GB）；`fp4`：Comfy-Org `qwen_3_4b_fp4_flux2`（逐层 nvfp4 + fp8，3.9 GB） |
| 文本编码器 `official`，9B 模型 | Qwen3-8B：`bf16` 分片（16.4 GB）；`fp8`：Comfy-Org `qwen_3_8b_fp8mixed`（逐层 fp8 + nvfp4，8.7 GB）；`fp4`：Comfy-Org `qwen_3_8b_fp4mixed`（6.8 GB） |
| 文本编码器 `official`，FLUX 3 | Qwen3-VL-4B：`bf16` 分片（8.9 GB）；`int8`：BFL Comfy `qwen3vl_4b_int8_convrot`（4.9 GB） |
| 文本编码器 `abliterated` | 同架构的社区去拒绝（abliterated）发布，`bf16` 分片（Apache-2.0）：`huihui-ai/Qwen3-4B-abliterated@ee287eef`、`huihui-ai/Huihui-Qwen3-8B-abliterated-v2@7d89db76`、`huihui-ai/Huihui-Qwen3-VL-4B-Instruct-abliterated@ce72a7c2` |
| VAE `small` | `black-forest-labs/FLUX.2-small-decoder`（Apache-2.0）：FLUX.2 潜空间下的完整 VAE，解码器便宜得多（快 1.4 倍，显存更少） |
| prompt upsampler（FLUX 3） | 完整的 Qwen3.5-9B。`official`：`black-forest-labs/flux-3-image-klein-pup` `bf16`（18.8 GB）、BFL Comfy INT8 ConvRot（9.8 GB）与 W4A8（6.7 GB）；`abliterated`：`prithivMLmods/flux-3-image-klein-prompt-upsampler-abliterated` `bf16`（18.8 GB） |

文本编码器加载时截断到 pipeline 读取的层数：FLUX.2 为 28 层（bf16 下 Qwen3-4B ≈ 6.4 GB，Qwen3-8B ≈ 12.7 GB），
FLUX 3 为 33 层，并以裸 Qwen3-VL 文本模型加载（FLUX 3 不向编码器输入像素）。abliterated 编码器走同一个加载器；
使用它时，指令模型拒绝描述的内容不再在条件编码阶段塌缩。

transformer 与文本编码器的选项相互独立。常用搭配的需求：

| 模型 | `--model-precision` | 文本编码器 | 所需空闲显存（GiB）：`resident` / `staged` / `streamed` | 许可 |
|---|---|---|---|---|
| `flux2-klein[-base]-4b` | `bf16` | `bf16`（默认） | 18.4 / 9.6 / 3.7 | Apache-2.0 |
| | `bf16` | `fp4` | 15.4 / 9.6 / 3.7 | |
| `flux2-klein[-base]-9b` | `bf16` | `bf16`（默认） | 33.3 / 19.3 / 4.7 | FLUX Non-Commercial |
| | `bf16` | `fp8` | 29.4 / 19.3 / 4.7 | |
| | `bf16` | `fp4` | 27.6 / 19.3 / 4.7 | |
| `flux3-klein[-base]` | `bf16` | `bf16`（默认） | 25.6 / 12.5 / 3.1 | FLUX Kommunity |
| | `int8` | `int8` | 17.5 / 7.5 / 2.9 | |
| | `int8` | `abliterated`（`bf16`） | 20.6 / 8.7 / 2.9 | |
| | `nvfp4` | `int8` | 17.0 / 7.0 / 3.1 | |

显存一列是使用模型自带 VAE、不带 prompt upsampler 的 1K 请求在每个 `--memory-plan` 级别下需要的空闲显存，由各组件的声明
推导得出（见[生成](#生成)）。manifest 中模型的 `memory` 表给出默认选项下的数值；其他组合在引擎启动时按同样的声明准入。
`resident` 按 VAE 整幅解码计（只有设备完全放不下整幅时才分块）；`streamed` 还希望主存放得下 transformer 的块
（4B 10.9 GiB，9B 20.3 GiB，FLUX 3 `bf16` 13.8 GiB，其量化文件约 9 GiB），放不下时每步从磁盘读取。
24 GB 显卡以 `staged` 运行 9B 模型。

量化文件经由共享的 `modoforge_runtime_common.comfy_quant` 加载器装成 comfy-kitchen `QuantizedTensor`
权重。INT8 ConvRot 在 Ampere 及以上有原生内核，fp8 在 Ada 及以上，NVFP4 在 Blackwell；其他 GPU 上这些线性层
按矩阵乘逐次反量化，显存占用不变。`doctor` 会报告哪些格式是原生的。所有精度都接受 LoRA；概念类 LoRA
与其他适配器一样通过 `loras add` 注册。

### 下载

```bash
export HF_TOKEN=...   # gated：FLUX.2 9B、FLUX 3 Klein 及其 Comfy 文件、Qwen3-4B-abliterated（需先在网页接受协议）
bin/models-pull --model flux2-klein-4b                                    # 默认选项
bin/models-pull --model flux3-klein --model-precision int8 --text-encoder-precision int8
bin/models-pull --model flux2-klein-4b --vae-decoder small                # 追加 small decoder
bin/models-pull --model flux3-klein --prompt-enhancer official            # 追加 INT8 prompt upsampler
bin/models-pull --component text_encoder-qwen3-4b-fp4                     # 按 id 拉取单个组件
```

`--model` 拉取其选项选中的组件并跳过已完整的组件，所以换一种精度或编码器只下载它自己的文件。
量化组件从 Comfy 仓库拉取 comfy-kitchen 权重文件，从官方仓库拉取模型配置（FLUX 3 编码器还含 processor 文件）。
gated 组件下载失败时，错误信息会提示需要先接受其许可。

## 画布

`--width/--height`（16 的倍数）优先；否则 `--aspect-ratio` 在 `--resolution-tier`（`1K` = 1024 边长，
原生尺度；`2K` = 2048 边长）下选预设。未指定尺寸的编辑沿用第一张参考图；超过一百万像素的参考图由
pipeline 缩放。

## 布局框（FLUX 3）

`--box` 每个元素一个 JSON 对象：文生图用 `{"id": "fox", "desc": "a red fox", "bbox": [top, left,
bottom, right]}`（0–1），编辑用 `{"id", "desc", "from": "target" | "ref_image_N", "src_bbox",
"tgt_bbox"}`（最多 16 个）。框由 prompt upsampler 写入 caption 的元素表，因此需要
`--prompt-enhancer official` 或 `abliterated`。

## LoRA

LoRA 是按 id 寻址的受管资产，不按路径：

```bash
bin/loras add --id my-style --repo org/repo --revision <sha> --filename style.safetensors --category style --workflow flux2-klein-4b --pull
bin/loras import --id brand --file /abs/brand.safetensors --category concept --workflow flux3-klein
bin/loras list
bin/loras inspect --id brand
```

workflow 为 `flux2-klein-4b`、`flux2-klein-9b`、`flux3-klein`。键布局转换交给 diffusers；runtime 只分类
目标（attention、MLP、embedder、text encoder）并拒绝文本编码器适配器。每次请求最多叠加 4 个可组合 LoRA，
写作 `--lora id[:scale]`。

## Prompt upsampling（FLUX 3）

`--prompt-enhancer official|abliterated` 把 prompt upsampler 作为 `flux3-*` 模型的第一个组件：生成 caption 时进入
显存（空闲组件让出空间），把请求扩写成 FLUX 3 训练时使用的详细 caption（文生图或编辑形式；给了 `--box` 时
附带元素表），随后把空间让给采样。caption 以 `caption` 字段返回。`off`（默认）把 prompt 当作成品 caption 直接编码。
`--prompt-enhancer-precision` 选择官方 upsampler 的权重：`int8`（默认）、`w4a8` 或 `bf16`；abliterated 只有 `bf16`。
upsampler 逐 token 生成，只能整体驻留：无论哪种内存模式都需要 21.3 GiB（`bf16`）、13.5 GiB（`int8`）
或 10.7 GiB（`w4a8`）空闲显存，设备不足时 server 在启动阶段直接报错。

## 生成

推理环境要求 Python 3.12，安装时固定使用 `transformers==5.26.0`、`huggingface-hub==2.5.0` 和 `diffusers==0.43.0`。

```bash
bin/generate --model flux2-klein-4b \
  --prompt 'A neon shop sign that reads "FLUX", rainy night' \
  --aspect-ratio 16:9 --seed 42 --output /abs/out.png

bin/generate --model flux3-klein-base --text-encoder abliterated \
  --prompt "Move the lamp to the left of the sofa" --reference /abs/room.png \
  --negative-prompt "blurry" --guidance-scale 3.5 --num-inference-steps 40 \
  --prompt-enhancer abliterated --output /abs/edit.png
```

`--memory-plan` 与组件选项是硬件 / 启动策略（server 中仅启动时生效）。生成结果与 server 的 load options
会报告补全后的选项以及它们选中的 `components`。

`--memory-plan` 限定所选组件如何共用显存。加载时只把各组件绑定到权重文件（bf16 分片与量化文件走同一路径）；
组件在管线第一次用到它时才进入显存，后续阶段需要空间时，空闲组件让出（先让末尾的块）。三个级别描述一次驻留的
结果：`resident`（全部常驻）、`staged`（每个组件在自己的阶段整体占用显存）、`streamed`（某个块栈——文本编码器的层
或 transformer 的块——有一部分块从检查点流式读取）。`auto` 按设备需要逐级退让，并如实报告达到的级别；显式指定
某一级即禁止更慢的方式。

manifest 为每个权重组件声明它支持的级别和加载后的占用（`memory_plans`、`memory`：块栈记录主干、块数、最大单块
与全部块，不可流式的组件记录完整大小），各模型的 `memory` 表由这些声明按默认选项推导。设备放不下所选模式时，在加载任何
权重之前以 `memory_plan_unfit` 报错：启动时按默认请求核算，之后每个请求开始时按其画幅和参考图再核算一次。
驻留按每次请求核算：去噪与解码的激活显存按画幅和参考图估算，整幅解码装不下时改用装得下的最大分块解码。
主存放不下流式 transformer 的块不会使请求失败，而是写入结果的 `warnings`。估算可能偏低：运行中显存耗尽的请求会从头
重跑，最多两次，耗尽显存的组件按更高的估算准入，整幅解码时耗尽的 VAE 改用分块解码；缺口写入日志，其中至多 1 GiB 保留给之后的请求，
仍放不下才以 `out_of_memory` 失败。

显存预算取启动时的空闲显存，每次请求重新探测；WDDM 驱动（Windows、WSL2）在显存不足时不报错而是换页到主存，
因此在这类环境下会把分配器上限设为该预算。主存预算取可用内存（计入 cgroup 限额）：流式 transformer 每步都要
重读的块在预算内留在主存，其余权重需要时再从检查点读取。server 在就绪前先加载 transformer，并在 load options
中列出规划的驻留结果；`doctor` 会打印这两个预算，以及两个默认模型各级别的需求与之对比的结果。

`--shared-gpu-memory <大小>`（`8G`、`8GB`、`512M`、`512MB`；server 中对应 load option `shared_gpu_memory`）
声明 WDDM 驱动可以借给本次运行的主存量（Windows 的“共享 GPU 内存”），其他环境传入会直接报错。设备预算放不下的
请求改按“预算 + 该值”准入，而不是以 `memory_plan_unfit` 拒绝；分配器上限同步抬高（torch 的上限不能超过显卡
自身显存，超过后只由驱动约束）。驱动把显存占满之后才分配的内容放进主存，之后不再迁回，无论先前的分配是否空闲，
所以这个参数换来的是“能跑”而不是速度：组件仍按设备预算轮换和流式，溢出的部分会慢一个数量级；某个组件需要的
显存超过设备预算、或实际占用超过准入额度时，会写入结果的 `warnings`。借出的内存来自 Windows 宿主机，WSL 内
测得的主存预算看不到这部分，需要自行留出余量。

`scripts/validate_memory_manifest.py`（用 runtime 自己的 Python 运行）逐个读取已下载权重的文件头，校验声明的占用
是否准确；`--print` 按 manifest 的声明形式输出实测值，`--activations` 跑一次默认请求并把各阶段实测的显存增长
与估算对比。加载时也会拒绝与声明不符的权重。

## Server

```bash
bin/server run --model flux3-klein --lora my-style \
  --state-file /tmp/flux.json --parent-pid $$ --transport tcp
```

协议 `image-generation-v1`：`POST /v1/image/generations`，`GET`/`DELETE`
`/v1/image/generations/{id}`。可组合 LoRA 在启动时预加载；请求可以改权重但不能新增 id。并发为 1。

# image-generation-minimax-h3 runtime

[English](README.md)

## 概述

基于 diffusers 0.43 `MiniMaxH3Image` modular pipeline 的 MiniMax-H3-Image 文生图与图像编辑独立 runtime。
只有一个 provider（`minimax-h3-image`），服务两个 model：官方网络及其剪枝形式。

该 checkpoint 经过两重蒸馏：引导已融入权重，采样固定为 6 步网格、每步一个输出头。两个 model 都不接受负面提示词、引导强度和步数：CLI 没有这些参数，server 会拒绝带这些字段的请求。

两个 model 都支持文生图，以及最多 16 张有序参考图的编辑（`--reference` 可重复）。提示词原样传给模型，其中按顺序用 `<Picture 1>`、`<Picture 2>`… 指代参考图。

## Model 与权重

`--model` 指定网络。实际加载的权重文件是组件，由组件选项决定；每个选项都可以省略：

| model | 网络 | `--model-precision` | `--text-encoder-precision` |
|---|---|---|---|
| `minimax-h3-image` | MiniMaxAI 官方 transformer | `bf16` | 省略时 `bf16`；另有 `int8`、`nvfp4` |
| `minimax-h3-image-pruned`（默认） | Comfy-Org 的剪枝 transformer（AdaLN curve 形式） | 省略时 `w4a8`；另有 `int8`、`bf16` | 省略时 `int8`；另有 `bf16`、`nvfp4` |

省略的选项取该 model 的第一个候选，两个 model 各有自己的顺序：官方网络是参考实现，所以它的条件编码器默认也用官方 bf16 分片。manifest 按 model 声明这些关系：`component_options` 是选项取值到组件 id 的映射，`components` 是任何选择都会用到的组件（VAE、tokenizer、processor、scheduler、pipeline index 和条件编码器的 config），`supported_components` 记录每个组件的文件、大小、许可、量化方案和内存。`models list` 报告每个组件的 `downloaded` 状态；每个选项都至少有一个候选齐全时，model 才报告已下载。

| 组件 | 来源 |
|---|---|
| transformer，官方 `bf16` | `MiniMaxAI/MiniMax-H3-Image@5f904730` diffusers 分片（66.3 GB） |
| transformer，剪枝 | `Comfy-Org/MiniMax-H3-Image@0bb149f5` 单文件：`bf16`（40.2 GB）、`int8_convrot`（21.0 GB）、`w4a8`（12.5 GB） |
| 条件编码器（Qwen3-VL-32B，取第 50 层） | 官方 `bf16` 分片（66.7 GB）；Comfy-Org `int8_convrot`（27.1 GB）与 `nvfp4_awq`（15.7 GB） |

transformer 与条件编码器的选项互相独立。常用搭配的需求：

| model | `--model-precision` | `--text-encoder-precision` | 用途 | 下载量 | 所需空闲显存（GiB）：`resident` / `staged` / `streamed` |
|---|---|---|---|---|---|
| `minimax-h3-image` | `bf16` | `bf16` | 参考质量，数据中心 GPU | 135.3 GB | 114.1 / 64.7 / 6.9 |
| `minimax-h3-image-pruned` | `bf16` | `bf16` | 剪枝网络的参考，工作站 GPU | 109.2 GB | 89.8 / 49.7 / 6.1 |
| `minimax-h3-image-pruned` | `int8` | `int8` | 消费级 GPU，质量优先 | 50.4 GB | 49.2 / 27.0 / 5.2 |
| `minimax-h3-image-pruned` | `w4a8` | `int8` | 消费级 GPU，默认 | 41.9 GB | 41.3 / 27.0 / 5.2 |
| `minimax-h3-image-pruned` | `w4a8` | `nvfp4` | 消费级 GPU，下载量最小 | 30.5 GB | 31.4 / 17.1 / 4.8 |

显存一列是 2K 文生图请求在每个 `--memory-plan` 级别下需要的空闲显存，由各组件的声明推导得出（见[生成](#生成)）。manifest 中 model 的 `memory` 表给出默认选项下的数值，其他组合在引擎启动时按同一批声明核算。`streamed` 还希望主存放得下 transformer 的块（官方 `bf16` 60 GiB、剪枝 `bf16` 36 GiB、`int8` 18 GiB、`w4a8` 10 GiB），放不下时每步从磁盘读取。

剪枝 transformer 是 Comfy-Org 的 ComfyUI 布局单文件（每个量化权重旁带 `comfy_quant` 描述符），由 comfy-kitchen 内核执行。它们以 AdaLN curve 形式保存 transformer：时间嵌入是采样得到的低秩表，每个 AdaLN 投影都已与它预先合成。INT8 与 W4A8 自 Ampere（sm80）起有原生内核；NVFP4 条件编码器被标记为仅权重量化，在每次矩阵乘内部反量化，任何 GPU 都能运行（`doctor` 会打印本机哪些格式是原生的）。

条件编码器及其 tokenizer、processor 与 MiniMax-H3（视频）发布的文件逐字节相同，按 `video-generation-minimax-h3` 使用的 pin 声明（`MiniMaxAI/MiniMax-H3@42ed227e`、`Comfy-Org/MiniMax-H3@54472221`）。该 runtime 的模型域里已有这些文件时，`models pull` 直接链接（同一文件系统用硬链接，否则用符号链接），不再重复下载。

```bash
bin/models-pull --model minimax-h3-image-pruned                                 # 默认选项
bin/models-pull --model minimax-h3-image-pruned --text-encoder-precision nvfp4  # 只多下载 NVFP4 条件编码器
bin/models-pull --model minimax-h3-image                                        # 官方网络与条件编码器
bin/models-pull --component transformer-comfy-int8                              # 按 id 拉取单个组件
```

`--model` 拉取其选项选中的组件并跳过已齐全的，所以换一种精度只会下载它自己的文件。

transformer、VAE 与 pipeline 配置遵循 MiniMax-H3-Image Community License，条件编码器文件遵循 MiniMax-H3 Community License；每个组件都列出自己的许可。MiniMax-H3-Image 许可有地域和条件限制：不覆盖欧盟、英国、韩国和美国；年收入超过 100 万美元，或以托管服务形式对外提供模型，需事先取得 MiniMax 书面授权；商业产品须在界面上显示 "MiniMax-H3-Image"。以许可原文为准。

## 画布

`--width/--height`（32 的倍数，最多 2000 万像素）优先；否则 `--aspect-ratio` 在 `--resolution-tier` 下选预设：`2K`（约 400 万像素，默认）或 `4K`（MiniMax 的 1600 万像素尺寸，4096x4096 至 6272x2688）。编辑时未给尺寸则按第一张参考图的比例、以该档面积取画布。

模型至少在 400 万像素上生成：更小的尺寸会在同比例的 400 万像素画布上去噪后缩回，开销与 2K 相同。参考图短边在 1024–2048 像素之间时保持原尺寸，否则缩放到较近的边界。

## LoRA

LoRA 是按 id 寻址的受管资产，不接受路径：

```bash
bin/loras add --id my-style --repo org/repo --revision <sha> --filename style.safetensors --category style --workflow image --pull
bin/loras import --id brand --file /abs/brand.safetensors --category character --workflow image
bin/loras list
bin/loras inspect --id brand
```

diffusers PEFT 键和 ComfyUI 键（`diffusion_model.blocks.N...`）都接受，经 transformer 的 adapter API 加载。attention 与 MLP adapter 可用于两个 model（量化组件上 comfy-kitchen 权重保留为 PEFT base layer）；作用于时间嵌入或 AdaLN 投影的 adapter 需要 `minimax-h3-image`，因为剪枝 model 以 curve 形式保存这些模块；作用于输出头的 adapter 会被拒绝。每次请求最多叠加 4 个 composable LoRA（`--lora id[:scale]`）。

## 生成

推理环境要求 Python 3.12，安装时固定使用 `transformers==5.26.0`、`huggingface-hub==2.5.0` 和 `diffusers==0.43.0`。

```bash
bin/generate --prompt 'A neon shop sign that reads "MINIMAX", rainy night' \
  --aspect-ratio 16:9 --resolution-tier 4K --seed 42 --output /abs/out.png

bin/generate --model minimax-h3-image-pruned --model-precision int8 \
  --prompt "Put the person of <Picture 1> on the beach of <Picture 2>" \
  --reference /abs/person.png --reference /abs/beach.png --output /abs/edit.png
```

`--memory-plan` 和 `--attention-backend` 是硬件策略，组件选项决定权重；它们在 server 中都只在启动时生效（load option 为 `memory_plan`、`attention_backend`、`model_precision`、`text_encoder_precision`）。生成结果和 server 的 load options 都会报告补全后的选项以及对应的组件 id。

`--memory-plan` 限定各组件如何共享设备。加载只是把每个组件绑定到它的权重文件，官方 bf16 分片与量化文件一视同仁；组件在 pipeline 首次运行到它时进入显存，后续阶段需要空间时空闲组件让出（先让出末尾的块）。各级别描述的是一次放置的结果：`resident`（全部常驻）、`staged`（各组件按阶段整体占用设备）、`streamed`（某个块堆栈，即条件编码器的层或 transformer 的块，部分从 checkpoint 流式读取）。`auto` 按设备需要逐级退让并报告最终级别；指定级别则禁止更慢的方式。

manifest 为每个权重组件声明它能运行的级别和加载后占用的大小（`memory_plans`、`memory`），各 model 的 `memory` 表由这些声明按其默认选项推导。设备放不下的计划会在加载任何东西之前以 `memory_plan_unfit` 失败：启动时按默认请求检查，每个请求开始时按它的画布和参考图再检查。放置按请求估算：去噪按画布和每张参考图估算，编码按条件编码器读取的参考图估算，解码按画布估算。VAE 始终按 256 像素分块工作，与官方发布的 pipeline 一致。主存放不下流式 transformer 的块时请求不会失败，而是在结果的 `warnings` 中报告。估算可能偏低：运行中显存耗尽的请求会从头重跑，最多两次，耗尽显存的组件按更高的估算准入；缺口写入日志，其中至多 1 GiB 保留给之后的请求，仍放不下才以 `out_of_memory` 失败。

设备预算是启动时的空闲显存，每个请求会重新探测；WDDM 驱动（Windows、WSL2）会把显存换页到主存而不是报错，因此分配器被限制在该预算内。`--shared-gpu-memory <size>`（`8G`、`512M`；server 中为 load option `shared_gpu_memory`）允许这类驱动借出主存：设备预算放不下的请求按"预算加这部分"准入，溢出到其中的部分会慢得多。`doctor` 会打印两个预算以及默认 model 各级别的需求。

`scripts/validate_memory_manifest.py`（用 runtime 的 Python 运行）逐文件头比较声明大小与已下载的权重；`--print` 按清单声明的形式输出实测值，`--activations` 运行一次默认请求并比较各阶段的实测增长与估算。加载本身也会拒绝与声明不符的权重。

## Server

```bash
bin/server run --model minimax-h3-image-pruned --lora my-style \
  --state-file /tmp/minimax-h3-image.json --parent-pid $$ --transport tcp
```

协议 `image-generation-v1`：`POST /v1/image/generations`、`GET`/`DELETE` `/v1/image/generations/{id}`。composable LoRA 在启动时预加载；请求可以调整权重但不能新增 id。并发为 1。

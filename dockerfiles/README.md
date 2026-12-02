# 模型运行环境

本目录整理了目标表中 2,153 个模型的运行环境。按模型编号或模型仓库查询 [models.csv](models.csv)，其中的环境编号可在 [runtime-profiles.csv](runtime-profiles.csv) 查到 Python、PyTorch、CUDA 和已记录的模型库版本。

## 平台和 CUDA 版本

显卡专用文件沿用 LightX2V 的 `Dockerfile_<显卡>_cu<版本>[_变体]` 顺序。A100 配方的容器架构为 Linux/amd64。A100 精度归档中，有 1,405 个模型保存了实际设备型号，均为 **NVIDIA A100-SXM4-40GB**。CUDA 版本表示 PyTorch 构建对应的运行时；宿主机驱动版本和编译工具链需另外核对。[LightX2V 的 Dockerfile 目录](https://github.com/ModelTC/LightX2V/tree/0e5e721e1242f3bfb4a29a5ee842353fd3ebfa62/dockerfiles)

| 平台 | CUDA | 环境 | Dockerfile |
| --- | --- | --- | --- |
| NVIDIA A100 | 11.7 | VBench 评测，Python 3.10.21、Torch 2.0.1 | [Dockerfile_a100_cu117_eval](Dockerfile_a100_cu117_eval) |
| NVIDIA A100 | 11.7 | Torch 核心，默认 Python 3.8.10、Torch 1.13.1 | [Dockerfile_a100_cu117_torch](Dockerfile_a100_cu117_torch) |
| NVIDIA A100 | 11.8 | Torch 核心，默认 Python 3.10.21、Torch 2.1.2 | [Dockerfile_a100_cu118_torch](Dockerfile_a100_cu118_torch) |
| NVIDIA A100 | 12.1 | Torch 核心，默认 Python 3.10.21、Torch 2.3.1 | [Dockerfile_a100_cu121_torch](Dockerfile_a100_cu121_torch) |
| NVIDIA A100 | 12.4 | 原 A100 基础环境，Ubuntu 20.04、Python 3.8.10、Torch 2.4.1 | [Dockerfile_a100_cu124](Dockerfile_a100_cu124) |
| NVIDIA A100 | 12.4 | 共享推理环境，Python 3.10.21、Torch 2.6.0、Diffusers 0.36.0、Transformers 4.51.3 | [Dockerfile_a100_cu124_py310](Dockerfile_a100_cu124_py310) |
| NVIDIA A100 | 12.4 | Torch 核心，默认 Python 3.10.21、Torch 2.5.1 | [Dockerfile_a100_cu124_torch](Dockerfile_a100_cu124_torch) |
| NVIDIA A100 | 12.6 | Python 3.10.21、Torch 2.8.0、cuDNN 9.10.2，见 M001679 的路线 | [Dockerfile_a100_cu126_py310](Dockerfile_a100_cu126_py310) |
| NVIDIA A100 | 12.6 | Torch 核心，默认 Python 3.10.21、Torch 2.7.0 | [Dockerfile_a100_cu126_torch](Dockerfile_a100_cu126_torch) |
| NVIDIA A100 | 12.8 | MiniSora 推理核心，Python 3.11.18、Torch 2.8.0，见 M001677 | [Dockerfile_a100_cu128_py311](Dockerfile_a100_cu128_py311) |
| NVIDIA A100 | 12.8 | Torch 核心，默认 Python 3.10.21、Torch 2.7.1 | [Dockerfile_a100_cu128_torch](Dockerfile_a100_cu128_torch) |
| Linux/amd64 | 无 CUDA wheel | Python 3.11.16、Torch 2.7.1+cpu。M001567 的计算后端另用 MLX CUDA | [Dockerfile_linux_amd64_cpu_torch](platforms/Dockerfile_linux_amd64_cpu_torch) |

### 寒武纪和沐曦

其他加速器沿用 LightX2V 的 `platforms/` 布局。CUDA 标签只出现在 NVIDIA 配方中。[其他平台的逐模型记录](platform-runs.csv)

| 平台 | 软件栈 | 历史镜像与使用方式 |
| --- | --- | --- |
| 寒武纪 MLU590-M9D | Cambricon PyTorch 后端。原进程可报告 `torch==2.9.1+cpu`，卡型号来自 cnmon 或运行结果 | [Dockerfile_cambricon_mlu590](platforms/Dockerfile_cambricon_mlu590) 默认引用 M000596 记录的本地 Diffusers 0.39.0 镜像；其他记录也有 Diffusers 0.36.0。 |
| 寒武纪 MLU 配方 | Ubuntu 24.04、Torch 2.9.1、Diffusers 0.36.0 | [Dockerfile_cambricon_mlu590_u2404_torch291](platforms/Dockerfile_cambricon_mlu590_u2404_torch291) 还原 8 个模型归档中的基座和 Python 依赖。M000196、M000216 的 pipeline 使用 `--target comfy`。 |
| 沐曦曦云 C500 | MACA 3.5.3、厂商 Torch 2.8.0+metax。模型可通过 `torch.cuda` 调用 MetaX 后端 | [Dockerfile_metax_c500_maca353](platforms/Dockerfile_metax_c500_maca353) 引用历史表登记的本地镜像 `mx-precision:maca3.5.3`。 |

这些文件从已有厂商环境构建。先在有权使用该镜像的机器上导入对应基镜像，按模型记录选择原版本，再从仓库根目录构建。可用 `--build-arg MLU_IMAGE=...`、`--build-arg BASE_IMAGE=...`（Ubuntu 24.04 配方）或 `--build-arg METAX_IMAGE=...` 指定已导入的本地标签，解释器可用 `--build-arg PYTHON=...` 指定。仓库只分发配方和环境元数据。沐曦也提供其官方 C500 软件栈的获取说明。[MetaX mcPyTorch](https://github.com/MetaX-MACA/mcPytorch)

```sh
docker build -f dockerfiles/platforms/Dockerfile_cambricon_mlu590 -t tianyi:cambricon-mlu590 dockerfiles/
docker build -f dockerfiles/platforms/Dockerfile_metax_c500_maca353 -t tianyi:metax-c500-maca353 dockerfiles/
```

寒武纪有 18 个模型留下 MLU590-M9D 实卡记录，其中 12 个来自精度结果归档，另 6 个有运行环境锁定清单和 cnmon 设备记录。部分环境记录了 Python 3.12.3、Torch 2.9.1+cpu 和 `torch_mlu==1.31.1+torch2.9.1`。字段 `driver` 中的 6.5.42 是寒武纪驱动版本。[Cambricon torch_mlu](https://github.com/Cambricon/torch_mlu)

沐曦历史表覆盖同一批 2,153 个模型，514 行登记了已完成的 RUN。独立归档里有 114 个模型的结果明确记录 C500 并产出了输出，其中 111 份启动日志直接给出了镜像标签；有 18 个模型在历史表中仍记为未完成。按上表的 C500 配方运行时，还需像原运行一样由 C500 主机提供设备和匹配的 MACA 库。

`models.csv` 的 `recorded_platforms` 汇总存在运行或历史完成证据的平台，`metax_historical_table_status` 保留历史表原状态。逐平台明细以 `device_record`、`archived_run_result`、`historical_table_completed` 区分设备证据、运行结果和表级登记。同一 RUN 可以同时有归档与历史表两行。`archived_build_recipe` 单独标记模型级构建配方，对应的 RUN 留空。启动日志没有给出 Torch 版本时，该归档行保留空值。

## 按模型选择环境

先看 `models.csv` 的 `reproduction_dockerfile` 确定原复现基础环境，再查 `runner_profiles` 选择精度运行时。原始容器的 Python 可以被启动命令和挂载的依赖覆盖。例如，原镜像提供 Python 3.8.10，但在 1,507 份已启动复现容器检查中，有 1,479 个模型的命令直接指定了 Python 3.10.21。在精度阶段，有 1,372 个模型的进程报告 Python 3.10.21、Torch 2.6.0+cu124 和 CUDA 12.4。

在仓库根目录构建共享推理环境，然后在装有 NVIDIA Container Toolkit 的 A100 主机上查看实际设备和 Torch 的 CUDA 版本。

```sh
docker build --platform linux/amd64 -f dockerfiles/Dockerfile_a100_cu124_py310 \
  -t tianyi:a100-cu124-py310 dockerfiles/
docker run --rm --gpus all tianyi:a100-cu124-py310 \
  python -c 'import torch; print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0))'
```

同一 CUDA 版本下有多个 Python 或 Torch 版本时，按 `runtime-profiles.csv` 对应行取 `framework_dockerfile`、`public_python_base` 和 `torch`。例如，以下命令构建 Python 3.11.16 与 Torch 2.5.1+cu124 的核心环境。

```sh
docker build --platform linux/amd64 -f dockerfiles/Dockerfile_a100_cu124_torch \
  --build-arg PYTHON_IMAGE=python:3.11.16-slim-bookworm@sha256:4b4c524dc3dce996864e030c7bd9c6b0e517597189fee48f48e05b499442444b \
  --build-arg TORCH_VERSION=2.5.1+cu124 -t tianyi:a100-cu124-py311-torch251 dockerfiles/
```

`related_stack_dockerfile` 按 Python 与 Torch 的精确版本关联常用环境。其余包应逐列核对。特定模型通过挂载加入的源码、权重、FlashAttention SM80 算子，以及 VBench 按维度加载的检测器、权重，仍需使用各自运行配方。历史 VBench 环境还有 OpenCLIP 3.3.0 与 VBench 0.1.5 对 timm 的互斥要求；公共 VBench 配方保留其 OpenAI CLIP 路线，使用 OpenCLIP 的评测应另行匹配依赖。Torch 核心配方的覆盖范围为解释器、指定 wheel 及其依赖。

## 如何读运行记录

原 A100 基础镜像的 Docker image ID 为 `sha256:3a820f5acdd38373f57f114e985f134fa4f9c022aee46d6c328241a790db3a49`。其公开重建配方固定上游 Ubuntu 基础镜像和原环境中 193 个 Python 发行包的版本。原镜像的 torch 为 `2.4.1+cu124`，torchvision 为可导入原生算子的 `0.19.1+cu121`；配方保留了这一组合。系统软件包使用 Ubuntu 仓库可用的修订版，新构建会产生自己的镜像 ID。

| 原复现证据 `reproduction_evidence` | 模型数 | 对应记录 |
| --- | ---: | --- |
| `container_inspect` | 1,506 | 已启动容器的 Docker inspect，记录关联模型及镜像 ID |
| `run_record` | 640 | 运行归档同时给出模型身份和镜像 ID |
| `diagnostic_container_inspect` | 1 | M000427 有诊断容器启动证据 |
| `run_instructions` | 1 | M000302 的运行说明指定镜像 |
| `hosted_service_reference` | 2 | M000062、M002220 有托管推理服务记录 |
| `no_local_checkpoint_record` | 3 | M001028、M001272、M002221 缺少目标权重的本地复现记录 |

`reproduction_platform` 和 `reproduction_image_cuda` 指原复现镜像面向的平台与内置 Torch CUDA；`observed_gpu` 单独记录实际取得的设备型号。`reproduction_record_sha256` 是所选证据文件的内容摘要。`reproduction_entry_python` 是容器命令可识别的解释器，`reproduction_pythonpath_count` 是显式 PYTHONPATH 条目数。`reproduction_reported_torch` 来自原复现资料。空白表示该来源没有提供可归属的值。

精度部分按模型合并本地保留记录与目标表所指 AOSS 归档，同一模型的多种环境用 `|` 分隔。两个表的统计均按模型去重，同一模型可能出现在多个版本组合或阶段。

| 精度字段 | 含义 |
| --- | --- |
| `runner_profiles` | 从实际进程环境、已加载模块或推理日志读出的版本。包括启动后退出的进程。 |
| `evaluation_reports` | 评测阶段的环境报告或清单，可单独匹配 VBench 等评测器。 |
| `other_reports` | 其余运行报告、准备阶段和声明，条目带有 `阶段=环境编号`。 |
| `started_images` | 可关联到本次运行和阶段的已启动容器镜像，或进程明确记录的镜像。 |
| `reported_images`、`recipe_image_id` | 分别为控制器或归档报告中记录的镜像，以及当前配方声明的镜像。旧记录可能列出其他内部镜像 ID。 |

版本表中 `runner_models`、`evaluation_models` 和 `report_models` 分别对应上述三类版本来源。只在精确 Python 版本、官方 Torch wheel 及对应 Linux/amd64 基础镜像均可核对时，才提供参数化配方。不同记录省略的包可能不同，环境编号区分记录中实际可见的字段。模型精度和通过状态沿用各自测试结果。

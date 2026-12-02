# NVIDIA A100 模型运行环境

这台服务器维护一个 NVIDIA A100 镜像，模型索引覆盖 2,153 个模型。[Dockerfile_a100_cu124](Dockerfile_a100_cu124) 的文件名沿用 LightX2V 的显卡专用命名顺序，`a100` 表示 NVIDIA A100，`cu124` 表示镜像内置 Torch 的 CUDA 12.4 运行时。[LightX2V 上游目录](https://github.com/ModelTC/LightX2V/tree/0e5e721e1242f3bfb4a29a5ee842353fd3ebfa62/dockerfiles)

原复现归档中，2,147 个模型的已启动容器或运行记录指向同一个 A100 镜像，另有 1 个模型的运行说明指定了该镜像。剩余 5 个模型只有托管服务记录或缺少本地目标权重记录。原镜像 ID 为 `sha256:3a820f5acdd38373f57f114e985f134fa4f9c022aee46d6c328241a790db3a49`。公开配方使用 Ubuntu 20.04（Linux/amd64）、Python 3.8.10、Torch 2.4.1+cu124 和原镜像中的 torchvision 0.19.1+cu121。它固定了原环境的 193 个 Python 发行包版本；重建镜像有自己的 ID。

## 构建一次

在仓库根目录执行以下命令。在装有 NVIDIA Container Toolkit 的 A100 主机上，第二条命令会打印 Python、Torch、CUDA 和实卡型号。

```sh
docker build --platform linux/amd64 -f dockerfiles/Dockerfile_a100_cu124 \
  -t tianyi:a100-cu124 dockerfiles/
docker run --rm --gpus all tianyi:a100-cu124 \
  python3 -c 'import platform, torch; print(platform.python_version(), torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0))'
```

## 选择模型用的 Python 环境

先在 [模型索引](models.csv) 查模型编号，再用 `runner_profiles` 或 `evaluation_reports` 的编号到 [运行时版本表](runtime-profiles.csv) 查所需解释器和软件包。多次运行留下的组合以 `|` 分隔。例如，1,372 个模型的进程记录了 Python 3.10.21、Torch 2.6.0+cu124、CUDA 12.4。这些运行通过挂载使用相应的解释器和依赖，基础镜像可以继续共用。A100 精度记录中有 1,405 个模型写明了实卡型号 `NVIDIA A100-SXM4-40GB`。

| 使用场景 | Python | PyTorch | 依赖清单 |
| --- | --- | --- | --- |
| 镜像默认环境 | 3.8.10 | 2.4.1+cu124 | [基础镜像的 Python 包](requirements-cu124.txt) |
| 常用共享推理环境 | 3.10.21 | 2.6.0+cu124 | [推理环境核心包](requirements-cu124-py310.txt) |
| VBench 视频评测 | 3.10.21 | 2.0.1+cu117 | [评测环境核心包](requirements-cu117-eval.txt) |

后两份清单用于各自的独立 Python 环境。其他版本按模型记录选择已经准备好的解释器和运行库。挂载目录时保留解释器符号链接所需的路径，并沿用该模型配方中 `PYTHONPATH` 和 `LD_LIBRARY_PATH` 的顺序。Torch 的 CUDA 版本可以随挂载环境改变，例如在同一个镜像中切换到评测环境后，Torch 会报告 CUDA 11.7。

下面的命令可在同一镜像中核对两套共享环境。将 `PYTHON_ROOT` 指向包含标准库的完整 CPython 3.10.21 安装目录，将 `SITE_PACKAGES` 指向所选环境的 `lib/python3.10/site-packages`。在原 A100 镜像中分别挂载推理与评测环境，实测可读到 Torch 2.6.0+cu124 和 2.0.1+cu117，两者的 torchvision 原生算子均可用。

```sh
docker run --rm --network none \
  --mount "type=bind,src=${PYTHON_ROOT},dst=/opt/python,readonly" \
  --mount "type=bind,src=${SITE_PACKAGES},dst=/opt/packages,readonly" \
  -e PYTHONDONTWRITEBYTECODE=1 -e PYTHONPATH=/opt/packages \
  --entrypoint /opt/python/bin/python3.10 tianyi:a100-cu124 \
  -c 'import torch, torchvision; print(torch.__version__, torch.version.cuda, torchvision.extension._has_ops())'
```

## 索引的证据范围

- `reproduction_*` 描述原复现入口和基础镜像。证据包括 1,506 份已启动容器检查、640 份运行记录、1 份诊断容器检查，以及上述 1 份运行说明。摘要列可用于核对对应的原始文件。
- `observed_gpu` 和 `runner_profiles` 来自实际进程或运行日志；`evaluation_reports` 和 `other_reports` 保存各阶段报告。`started_images` 记录能与已启动容器或进程绑定的镜像，`reported_images` 与 `recipe_image_id` 分别来自报告与配方。
- 版本表按记录中可见的字段汇总，空白表示该来源未给出可核实的值。模型所需权重、专用算子和评测数据见各自运行配方。

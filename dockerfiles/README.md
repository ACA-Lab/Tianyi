# NVIDIA A100 images

| Image | Runtime | Models and evaluations |
| --- | --- | --- |
| [a100-cu124](Dockerfile_a100_cu124) | CUDA 12.4 · Python 3.8 / PyTorch 2.4.1 and Python 3.10 / PyTorch 2.6.0 | Image, video and 3D inference, [GSO geometry](../evaluation/gso_geometry/), [HSRD appearance](../evaluation/hsrd_appearance/), [ImgEdit Judge](../evaluation/imgedit/), [MNIST feature KID](../evaluation/mnist_kid/) |
| [a100-cu117](Dockerfile_a100_cu117) | CUDA 11.7 · Python 3.10 / PyTorch 2.0.1 | [GenEval](../evaluation/geneval/), [VBench image-to-video](../evaluation/vbench_i2v/), [VBench text-to-video](../evaluation/vbench_t2v/) |

The launcher pulls the required image on first use. [Sign in to GHCR](https://docs.github.com/en/packages/working-with-a-github-packages-registry/working-with-the-container-registry#authenticating-with-a-personal-access-token-classic) using a classic personal access token with `read:packages` and an account with access to the package.

```bash
docker login ghcr.io
```

On Linux, set `TIANYI_DOCKER_NETWORK=host` for a run that needs to reach a proxy bound to the host's loopback address.

[Publish A100 image](../.github/workflows/publish-a100.yml) · [Model entry points](../README.md) · [A100 runtime inventory](../docs/a100/runtime-profiles.csv)

## MetaX C500

Follow the [C500 setup](../tianyi/platforms/MUXI_C500/README.md#setup) to build the [shared image](Dockerfile_MUXIC500) and select a GPU. [Isotropic3D](../tianyi/platforms/MUXI_C500/isotropic3d/README.md#inference) uses a separate image.

## MLU590 images

The [MLU590 Dockerfile](Dockerfile_MLU590) provides a shared Cambricon ComfyUI runtime. It uses a Cambricon NeuWare base with PyTorch 2.9.1 and `torch_mlu` 1.31.1. Set `MLU_BASE_IMAGE` to the Cambricon image available on your server. The default Python path is `/torch/venv3/pytorch/bin/python`. Set the `MLU_PYTHON` build argument if your vendor image installs the same runtime elsewhere.

```bash
docker build -f dockerfiles/Dockerfile_MLU590 \
  --build-arg MLU_BASE_IMAGE="$MLU_BASE_IMAGE" -t tianyi:mlu590-comfyui dockerfiles/
```

Qwen Edit uses the same base image and its `/torch/venv3/pytorch_infer` environment. The build stage installs Diffusers 0.36.0 and PEFT 0.17.1 and checks the [runtime package versions](copy-qwen-edit-runtime.py) before copying them into the shared image. Set `MLU_QWEN_EDIT_RUNTIME_IMAGE` only if your Cambricon inference environment comes from a separate image.

Use Docker with the Buildx plugin. If Docker has no default bridge, use `docker build --network=host` on a trusted host and export `TIANYI_MLU_DEFAULT_NETWORK=host` before running inference or evaluation. You can also set this variable to an existing Docker network. Explicit network settings in the launcher take precedence, including `TIANYI_GENEVAL_NETWORK` for CPU scoring.

If Docker Hub is unreachable, use the same four image tags from Amazon ECR Public. Run this check from the repository root. To build the image, replace `--check` with `--load -t tianyi:mlu590-comfyui`.

```bash
docker buildx build --check -f dockerfiles/Dockerfile_MLU590 \
  --build-arg MLU_BASE_IMAGE="$MLU_BASE_IMAGE" \
  --build-context debian:13-slim=docker-image://public.ecr.aws/docker/library/debian:13-slim \
  --build-context ubuntu:20.04=docker-image://public.ecr.aws/docker/library/ubuntu:20.04 \
  --build-context ubuntu:22.04=docker-image://public.ecr.aws/docker/library/ubuntu:22.04 \
  --build-context node:20.19.5-bullseye-slim=docker-image://public.ecr.aws/docker/library/node:20.19.5-bullseye-slim \
  dockerfiles/
```

The MLU590 image uses the vendor's MMCV build in `/torch/venv3/pytorch_infer` for [GenEval scoring](../evaluation/geneval/README.md#mlu590). [ImgEdit scoring](../evaluation/imgedit/README.md#mlu590) uses Cambricon FlashAttention `2.7.4+mlu0.16.1.pt2.9` from the base image and its own pinned Transformers packages.

[Flex.1-alpha-Redux inference](../tianyi/platforms/MLU_590/flex_1_alpha_redux/README.md) · [GenEval on MLU590](../evaluation/geneval/README.md#mlu590) · [VBench I2V on MLU590](../evaluation/vbench_i2v/README.md#mlu590)

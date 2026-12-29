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

## Ascend 910B

Use an x86-64 host with Docker, Python 3, the Ascend driver and CANN 9.1.0 under `/usr/local/Ascend`. Build the [shared image](ascend910b/Dockerfile) once from the repository root.

```sh
docker build -t tianyi:ascend910b -f dockerfiles/ascend910b/Dockerfile dockerfiles
mkdir -p outputs
```

The launcher defaults to NPU 0. If another container uses that device, set `NPU_ID` to a free one. The launcher mounts `outputs/` at `/outputs` and reuses the host caches selected by `HF_HOME` and `TORCH_HOME`.

For gated weights, request access on the Hugging Face model page and sign in on the host with the same `HF_HOME`.

GenEval uses [a100-cu117](Dockerfile_a100_cu117) for prompts and scoring. Models that need COCO reference images also use [a100-cu124](Dockerfile_a100_cu124). Both run on CPU and are pulled on first use.

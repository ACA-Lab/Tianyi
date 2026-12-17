# Docker images

## MetaX C500

The C500 launchers use [tianyi:muxic500](Dockerfile_MUXIC500) for inference and evaluation. Follow the [C500 setup](../tianyi/platforms/MUXI_C500/README.md#setup) to build the image and select a GPU.

## NVIDIA A100 images

| Image | Runtime | Models and evaluations |
| --- | --- | --- |
| [a100-cu124](Dockerfile_a100_cu124) | CUDA 12.4 · Python 3.8 / PyTorch 2.4.1 and Python 3.10 / PyTorch 2.6.0 | Image, video and 3D inference, [GSO geometry](../evaluation/gso_geometry/), [HSRD appearance](../evaluation/hsrd_appearance/), [ImgEdit Judge](../evaluation/imgedit/), [MNIST feature KID](../evaluation/mnist_kid/) |
| [a100-cu117](Dockerfile_a100_cu117) | CUDA 11.7 · Python 3.10 / PyTorch 2.0.1 | [GenEval](../evaluation/geneval/), [VBench image-to-video](../evaluation/vbench_i2v/), [VBench text-to-video](../evaluation/vbench_t2v/) |

The launcher uses local images tagged `tianyi:a100-cu124` and `tianyi:a100-cu117`. To pull the published CUDA 11.7 image, [sign in to GHCR](https://docs.github.com/en/packages/working-with-a-github-packages-registry/working-with-the-container-registry#authenticating-with-a-personal-access-token-classic) using a classic personal access token with `read:packages` and an account with access to the package.

```bash
docker pull ghcr.io/aca-lab/tianyi:a100-cu117
docker tag ghcr.io/aca-lab/tianyi:a100-cu117 tianyi:a100-cu117
```

The launcher builds a missing image on first use. To build both from the repository root, run

```bash
docker build -f dockerfiles/Dockerfile_a100_cu124 -t tianyi:a100-cu124 dockerfiles/
docker build -f dockerfiles/Dockerfile_a100_cu117 -t tianyi:a100-cu117 dockerfiles/
```

On Linux, set `TIANYI_DOCKER_NETWORK=host` for a run that needs to reach a proxy bound to the host's loopback address.

[Model entry points](../README.md) · [A100 runtime inventory](../docs/a100/runtime-profiles.csv)

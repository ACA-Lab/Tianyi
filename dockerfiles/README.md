# NVIDIA A100 images

| Image | Python | PyTorch | CUDA | Used by |
| --- | --- | --- | --- | --- |
| [a100-cu124](Dockerfile_a100_cu124) | 3.8 | 2.4.1 | 12.4 | Stable Diffusion inference with Diffusers 0.30 |
| [a100-cu124-py310](Dockerfile_a100_cu124_py310) | 3.10 | 2.6.0 | 12.4 | Diffusers 0.36 inference and [MNIST feature KID](../evaluation/mnist_kid/) |
| [a100-cu124-ltx](Dockerfile_a100_cu124_ltx) | 3.10 | 2.6.0 | 12.4 | [LTX 2.3 Audio Reactive](../tianyi/models/ltx_audio_reactive/) |
| [a100-cu124-imgedit-eval](Dockerfile_a100_cu124_py310) | 3.10 | 2.6.0 | 12.4 | [ImgEdit Judge](../evaluation/imgedit/) |
| [a100-cu117-vbench](Dockerfile_a100_cu117_vbench) | 3.10 | 2.0.1 | 11.7 | [VBench I2V scoring](../evaluation/vbench_i2v/) |
| [a100-cu117-eval](Dockerfile_a100_cu117_eval) | 3.10 | 2.0.1 | 11.7 | [GenEval scoring](../evaluation/geneval/) |

The launch scripts build the corresponding image on first use. To build the images directly, run from the repository root:

```bash
docker build -f dockerfiles/Dockerfile_a100_cu124 -t tianyi:a100-cu124 dockerfiles/
docker build -f dockerfiles/Dockerfile_a100_cu124_py310 -t tianyi:a100-cu124-py310 dockerfiles/
docker build --target imgedit_eval -f dockerfiles/Dockerfile_a100_cu124_py310 -t tianyi:a100-cu124-imgedit-eval dockerfiles/
docker build -f dockerfiles/Dockerfile_a100_cu117_eval -t tianyi:a100-cu117-eval dockerfiles/
```

The CUDA 12.4 inference image is also published as `ghcr.io/aca-lab/tianyi:a100-cu124`. [Image build and publication](https://github.com/ACA-Lab/Tianyi/actions/workflows/publish-a100.yml)

[Model inventory](../docs/a100/models.csv) · [Recorded runtime versions](../docs/a100/runtime-profiles.csv)

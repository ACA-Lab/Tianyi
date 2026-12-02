# NVIDIA A100 images

| Image | Python | PyTorch | CUDA | Used by |
| --- | --- | --- | --- | --- |
| [a100-cu124](Dockerfile_a100_cu124) | 3.8 | 2.4.1 | 12.4 | [HighRiseMixV2](../tianyi/models/highrise_mix/), [Dungeons-and-Diffusion](../tianyi/models/dungeons_and_diffusion/), [Vintedois v0.2](../tianyi/models/vintedois_diffusion_v0_2/) |
| [a100-cu124-py310](Dockerfile_a100_cu124_py310) | 3.10 | 2.6.0 | 12.4 | [LiveArcaMix](../tianyi/models/live_arca_mix/), [DDPM MNIST](../tianyi/models/ddpm_mnist/), [Qwen-Image-Edit-2511-FP8](../tianyi/models/qwen_image_edit_2511_fp8/), [Vintedois v0.1](../tianyi/models/vintedois_diffusion_v0_1/) |
| [a100-cu124-imgedit-eval](Dockerfile_a100_cu124_py310) | 3.10 | 2.6.0 | 12.4 | [ImgEdit Judge](../evaluation/imgedit/) |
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

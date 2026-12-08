# Obama portrait DDPM on MetaX C500

This unconditional diffusion model generates 128 × 128 portraits. The launcher downloads the [author’s weights](https://huggingface.co/nroggendorff/obama) from Hugging Face and uses the same FP32 sampling settings as A100, including 150 denoising steps.

From the repository root, with the shared [C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) built:

```sh
MUXI_RENDER_DEVICE=/dev/dri/renderD128 TIANYI_OUTPUT_DIR=outputs/obama_ddpm \
  bash tianyi/platforms/MUXI_C500/obama_ddpm/run.sh --seed 42 --output-dir /outputs
```

## Evaluation

```sh
MUXI_RENDER_DEVICE=/dev/dri/renderD128 python3 -m evaluation.obama_portraits.evaluate_MUXIC500
```

The [evaluation](../../../../evaluation/obama_portraits/README.md) compares 53 generated portraits with 53 crops from public government photographs.

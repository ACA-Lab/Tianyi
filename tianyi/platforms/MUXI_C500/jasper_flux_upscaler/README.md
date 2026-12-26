# Jasper FLUX.1-dev ControlNet Upscaler on MetaX C500

The Jasper ControlNet guides FLUX.1-dev with a bicubic enlargement of the input
to produce a 4× RGB image. Both platforms use BF16, model CPU offload,
20 denoising steps, guidance 3.5 and ControlNet strength 0.6.

## Inference

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500)
and set `MUXI_RENDER_DEVICE` to your card's render node. The first run downloads
the [ControlNet](https://huggingface.co/jasperai/Flux.1-dev-Controlnet-Upscaler/tree/866bf7df8056351506e264551a37a3035e571954)
and [FLUX.1-dev](https://huggingface.co/black-forest-labs/FLUX.1-dev/tree/45d95c497444bbaebe766e1528792fc9158c0c3a).
Set `HF_TOKEN` to a Hugging Face token with access to FLUX.1-dev.

Example input · [portrait.jpg](../../../models/jasper_flux_upscaler/portrait.jpg)

```sh
bash tianyi/platforms/MUXI_C500/jasper_flux_upscaler/run.sh \
  --image /workspace/tianyi/models/jasper_flux_upscaler/portrait.jpg \
  --output /outputs/upscaled.png
```

## Evaluation

The [Commons portrait benchmark](../../../../evaluation/commons_portraits/README.md)
reconstructs 96 portraits at 512 × 512 from 128 × 128 inputs using empty prompts
and seeds 42–137. C500 averaged **24.322478 dB PSNR** and **0.733323 SSIM**.

```sh
python3 -m evaluation.commons_portraits.evaluate_MUXIC500 --model jasper_flux_upscaler
```

# Jasper FLUX.1-dev ControlNet Upscaler on MLU590

This model enlarges an RGB image by 4× using a bicubic condition and the FLUX.1-dev pipeline. It follows the A100 settings with BF16, 20 denoising steps, guidance 3.5 and ControlNet strength 0.6. Components move to the MLU as needed. Set `HF_TOKEN` after accepting the FLUX.1-dev license. [ControlNet](https://huggingface.co/jasperai/Flux.1-dev-Controlnet-Upscaler/tree/866bf7df8056351506e264551a37a3035e571954) · [Base model](https://huggingface.co/black-forest-labs/FLUX.1-dev/tree/45d95c497444bbaebe766e1528792fc9158c0c3a)

## Inference

The prompt is empty unless supplied with `--prompt`.

Example input · [portrait.jpg](../../../models/jasper_flux_upscaler/portrait.jpg)

```bash
bash tianyi/platforms/MLU_590/jasper_flux_upscaler/run.sh \
  --image /workspace/tianyi/models/jasper_flux_upscaler/portrait.jpg \
  --output /outputs/upscaled.png
```

## Evaluation

```bash
python3 evaluation/commons_portraits/evaluate_MLU590.py --model jasper_flux_upscaler
```

The evaluator downloads 96 Wikimedia Commons portraits, reconstructs them from 128 × 128 inputs, and records full-frame RGB PSNR and SSIM. [Dataset and scoring](../../../../evaluation/commons_portraits/README.md)

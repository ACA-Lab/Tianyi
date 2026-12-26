# PixArt-Sigma with SDXL VAE and T5 on MLU590

This text-to-image pipeline pairs the [PixArt-Sigma transformer](https://huggingface.co/PixArt-alpha/PixArt-Sigma-XL-2-1024-MS) with the [T5 encoder and SDXL VAE](https://huggingface.co/PixArt-alpha/pixart_sigma_sdxlvae_T5_diffusers). The launcher downloads both [pinned releases](../../../models/pixart_sigma_sdxlvae_t5/config.json) from Hugging Face.

## Inference

The transformer runs in FP16 and the SDXL VAE decodes in FP32 on one MLU590. This example generates a 512 × 512 image with 50 DPM-Solver++ steps and guidance 7.5.

```bash
bash tianyi/platforms/MLU_590/pixart_sigma_sdxlvae_t5/run.sh \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/pixart_sigma_sdxlvae_t5/bench.png
```

## GenEval

Run from the repository root. The evaluator generates 100 images on MLU590 and scores them on CPU using the same Docker image. The archived [GenEval](../../../../evaluation/geneval/README.md) scores were **0.76875** on MLU590 and **0.76875** on A100.

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model pixart_sigma_sdxlvae_t5
```

# PixArt-Sigma XL/2 1024 MS on MLU590

[PixArt-Sigma](https://huggingface.co/PixArt-alpha/PixArt-Sigma-XL-2-1024-MS) is a text-to-image transformer. The launcher downloads the [pinned weights](../../../models/pixart_sigma_xl_2_1024_ms/config.json) from Hugging Face and uses the Sigma pipeline with up to 300 text tokens.

## Inference

The transformer and VAE run in FP16 on one MLU590. The patch projection and first self-attention layer follow the A100 rounding order. This example generates a 512 × 512 image with 50 DPM-Solver++ steps and guidance 7.5.

```bash
bash tianyi/platforms/MLU_590/pixart_sigma_xl_2_1024_ms/run.sh \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/pixart_sigma_xl_2_1024_ms/bench.png
```

## GenEval

Run from the repository root. The evaluator generates 100 images on MLU590 and scores them on CPU using the same Docker image. The [GenEval](../../../../evaluation/geneval/README.md) scores were **0.80000** on MLU590 and **0.81875** on A100.

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model pixart_sigma_xl_2_1024_ms
```

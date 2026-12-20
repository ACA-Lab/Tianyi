# PixArt-XL/2 1024 MS on MLU590

[PixArt-XL/2](https://huggingface.co/PixArt-alpha/PixArt-XL-2-1024-MS) generates images from text with the PixArt-Alpha pipeline. The launcher downloads the [pinned checkpoint](../../../models/pixart_xl_2_1024_ms/config.json) from Hugging Face.

## Inference

The MLU590 runs the transformer in FP16 and the VAE in FP32. Decoding in FP16 produced black images. This example generates a 512 × 512 image with 50 DPM-Solver++ steps and guidance 7.5.

```bash
bash tianyi/platforms/MLU_590/pixart_xl_2_1024_ms/run.sh \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/pixart_xl_2_1024_ms/bench.png
```

## GenEval

Run from the repository root. The evaluator generates 100 images on MLU590 and scores them on CPU using the same Docker image. The archived [GenEval](../../../../evaluation/geneval/README.md) scores were **0.77500** on MLU590 and **0.77500** on A100.

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model pixart_xl_2_1024_ms
```

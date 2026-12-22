# Stable Diffusion 3.5 Large Turbo F16 on MLU590

[Stable Diffusion 3.5 Large Turbo F16](https://huggingface.co/city96/stable-diffusion-3.5-large-turbo-gguf/tree/527c5548afc123f309238ca6bce7dfe3349aa997) generates images from text in four Euler steps. This workflow uses the city96 F16 GGUF checkpoint with CLIP-L, CLIP-G and T5-XXL. A100 and MLU590 use the same [weights](../../../models/sd35_large_turbo_f16/config.json) and [ComfyUI workflow](../../../models/sd35_large_turbo_f16/workflow.json) with CFG 1.0 and shift 3.0.

## Inference

Run from the repository root. The first run downloads the checkpoint, text encoders and VAE from Hugging Face. Sign in with an account that has access to [Stable Diffusion 3.5 Large](https://huggingface.co/stabilityai/stable-diffusion-3.5-large) to download its CLIP-G encoder and VAE.

```bash
bash tianyi/platforms/MLU_590/sd35_large_turbo_f16/run.sh \
    --prompt 'a wooden fishing boat on a still lake at dawn' --seed 42 \
    --output /outputs/sd35_large_turbo_f16/sample.png
```

## GenEval

The [GenEval script](../../../../evaluation/geneval/README.md) generates 100 images on MLU590 with seeds 42–141 and scores them on CPU. The run scored **0.92500** on MLU590 and **0.92500** on A100. Both scores include all 100 prompts.

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model sd35_large_turbo_f16
```

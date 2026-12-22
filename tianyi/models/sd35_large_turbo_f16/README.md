# Stable Diffusion 3.5 Large Turbo F16

[Stable Diffusion 3.5 Large Turbo F16](https://huggingface.co/city96/stable-diffusion-3.5-large-turbo-gguf/tree/527c5548afc123f309238ca6bce7dfe3349aa997) generates images from text in four Euler steps. This workflow uses the city96 F16 GGUF checkpoint with CLIP-L, CLIP-G and T5-XXL. The [workflow](workflow.json) follows [Stability AI's Turbo settings](https://github.com/Stability-AI/sd3.5/blob/main/sd3_infer.py) with CFG 1.0 and shift 3.0. Output resolution is 1024 × 1024.

## Inference

```bash
bash tianyi/models/sd35_large_turbo_f16/run.sh --prompt 'a wooden fishing boat on a still lake at dawn' --seed 42 --output /outputs/sd35_large_turbo_f16/sample.png
```

## GenEval

On A100, [GenEval](../../../evaluation/geneval/README.md) accepted 80/80 single-object images and 17/20 two-object images. Mean category accuracy was **0.92500**.

```bash
python3 evaluation/geneval/evaluate.py --model sd35_large_turbo_f16
```

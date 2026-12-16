# Qwen 360 Diffusion on MLU590

Qwen 360 Diffusion is a LoRA for generating equirectangular panoramas with
Qwen-Image. The pipeline moves weights from host memory to MLU590 one layer at a
time for BF16 inference. VAE tiling keeps the memory needed for decoding down.

## Inference

Run from the repository root. The first run downloads
[Qwen-Image](https://huggingface.co/Qwen/Qwen-Image/tree/75e0b4be04f60ec59a75f475837eced720f823b6)
and the [panorama LoRA](https://huggingface.co/ProGamerGov/qwen-360-diffusion/tree/f63e5de60bd27b7d9af9c64f8c591381775ea9aa).
The [shared settings](../../../models/qwen_360_diffusion/config.json) use the LoRA
at scale 1.0, 12 steps at 1024 × 512, true CFG 4.0 and a CPU generator. The
negative prompt is `distorted, blurry, seams`.

```bash
bash tianyi/platforms/MLU_590/qwen_360_diffusion/run.sh \
    --prompt 'a lakeside campsite at dawn' --seed 42 --output /outputs/qwen_360_diffusion/lake.png
```

## Evaluation

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model qwen_360_diffusion
```

[GenEval](../../../../evaluation/geneval/README.md) uses 100 prompts with seeds
42–141. The CPU evaluator counted 80/80 single-object and 16/20 two-object
prompts as correct. Mean accuracy was **0.90000** on MLU590 and **0.89375** on A100.

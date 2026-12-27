# Qwen-Image HeadshotX on Ascend 910B

The first run downloads [Qwen-Image](https://huggingface.co/Qwen/Qwen-Image) and the [HeadshotX LoRA](https://huggingface.co/prithivMLmods/Qwen-Image-HeadshotX). The adapter runs at scale 1 with 50 Euler steps at 1024 × 1024.

```bash
tianyi/platforms/Ascend_910B/qwen_image_headshotx/run.sh \
    --prompt 'face headshot, a woman in a navy blazer in a photography studio' \
    --seed 42 --output /outputs/portrait.png
```

Score the first 100 [GenEval prompts](../../../../evaluation/geneval/) on CPU.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model qwen_image_headshotx
```

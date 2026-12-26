# Qwen-Image HeadshotX on MLU590

[HeadshotX](https://huggingface.co/prithivMLmods/Qwen-Image-HeadshotX/tree/6b4a5d201b96a4e417fd7791fc66935b4e9fbc42) is a portrait LoRA for [Qwen-Image](https://huggingface.co/Qwen/Qwen-Image/tree/75e0b4be04f60ec59a75f475837eced720f823b6). The runner downloads both checkpoints and uses the matched BF16 settings on A100 and MLU590. Images are 1024 × 1024 with 50 sampling steps and true CFG 4.

```sh
bash tianyi/platforms/MLU_590/qwen_image_headshotx/run.sh \
    --prompt 'face headshot, a woman in a navy blazer in a photography studio' \
    --seed 42 --output /outputs/portrait.png
```

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model qwen_image_headshotx
```

The evaluation uses the same first 100 GenEval prompts and seeds as A100.

# Qwen-Image HeadshotX

HeadshotX is a portrait LoRA for Qwen-Image. The runner downloads the base model and applies the adapter at scale 1. It uses the author's 1024 × 1024 setup with 50 Euler steps, true CFG 4 and a CPU generator. [Model](https://huggingface.co/prithivMLmods/Qwen-Image-HeadshotX/tree/6b4a5d201b96a4e417fd7791fc66935b4e9fbc42) · [Configuration](config.json)

## Inference

```sh
bash tianyi/models/qwen_image_headshotx/run.sh \
    --prompt 'face headshot, a woman in a navy blazer in a photography studio' \
    --seed 42 --output /outputs/portrait.png
```

## GenEval

```sh
python3 evaluation/geneval/evaluate.py --model qwen_image_headshotx
```

GenEval generates one image per prompt for the first 100 prompts with seeds 42–141. [GenEval protocol](../../../evaluation/geneval/README.md)

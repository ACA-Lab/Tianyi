# Qwen-Image HeadshotX

Apply the named adapter at scale 1 over Qwen-Image. The archived run generated 512 × 512 images at 20 steps and true CFG 4 with a CPU generator. It used sequential CPU offload on one A100. [Model](https://huggingface.co/prithivMLmods/Qwen-Image-HeadshotX/tree/6b4a5d201b96a4e417fd7791fc66935b4e9fbc42) · [Configuration](config.json)

```sh
bash tianyi/models/qwen_image_headshotx/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/qwen_image_headshotx/bench.png
```

GenEval accepted 79/80 single-object images and 20/20 two-object images across 100 prompts. Mean category accuracy was **0.99375**. [GenEval protocol](../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate.py --model qwen_image_headshotx
```

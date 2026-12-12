# ERNIE Image Turbo

The archived run used CPU offload on one A100. The prompt enhancer, text encoder and transformer ran in BF16. The VAE decoded tiles in FP32. It generated 848 × 1264 images with 8 steps and guidance scale 1. The native prompt enhancer ran for every prompt, with its random seed synchronized to the latent generator. [Model release](https://huggingface.co/baidu/ERNIE-Image-Turbo/tree/bc68c81e2a1730a394d5fc9fae70713dee940140) · [Generation settings](config.json)

```bash
bash tianyi/models/ernie_image_turbo/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/ernie_image_turbo/bench.png
```

Run all 100 GenEval prompts from the repository root. The archived score was **0.94375**, with 75 of 80 single-object prompts and 19 of 20 two-object prompts correct. [GenEval protocol](../../../evaluation/geneval/README.md)

```bash
python3 evaluation/geneval/evaluate.py --model ernie_image_turbo
```

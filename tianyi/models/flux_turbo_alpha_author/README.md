# FLUX.1 Turbo Alpha on A100

[Turbo Alpha](https://huggingface.co/alimama-creative/FLUX.1-Turbo-Alpha/blob/7b29bf041b413949089d78b826a5c9726e3c8e50/README.md#diffusers) is a LoRA distilled for eight-step generation with [FLUX.1-dev](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev). This entry follows the authors’ Diffusers example. It fuses the adapter at strength 1 and generates 1024 × 1024 images in BF16 with guidance 3.5.

## Inference

Run from the repository root. The first run downloads the base model and adapter. The [28-step FP16 run](../flux_turbo_alpha/README.md) has its own entry point.

```sh
bash tianyi/models/flux_turbo_alpha_author/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/flux_turbo_alpha_author/bench.png
```

## Evaluation

[GenEval](../../../evaluation/geneval/README.md) uses the first 100 prompts and CPU seeds 42–141.

```sh
python3 evaluation/geneval/evaluate.py --model flux_turbo_alpha_author
```

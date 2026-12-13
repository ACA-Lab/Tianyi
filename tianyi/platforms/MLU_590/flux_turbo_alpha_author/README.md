# FLUX.1 Turbo Alpha on MLU590

[Turbo Alpha](https://huggingface.co/alimama-creative/FLUX.1-Turbo-Alpha/blob/7b29bf041b413949089d78b826a5c9726e3c8e50/README.md#diffusers) is an eight-step LoRA for FLUX.1-dev. The MLU launcher reads the [A100 settings](../../../models/flux_turbo_alpha_author/config.json) and fuses the adapter at strength 1. Both platforms use BF16, guidance 3.5 and 1024 × 1024 output.

## Inference

Run from the repository root. The first run downloads [FLUX.1-dev](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev) and the adapter.

```sh
bash tianyi/platforms/MLU_590/flux_turbo_alpha_author/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/flux_turbo_alpha_author/bench.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100 prompts with a CPU generator seeded from 42 to 141.

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model flux_turbo_alpha_author
```

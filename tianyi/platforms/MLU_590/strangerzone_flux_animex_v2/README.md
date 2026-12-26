# FLUX Animex v2 on MLU590

FLUX Animex v2 is an anime-style LoRA for FLUX.1-dev. The launcher downloads the pinned adapter and base weights. Both platforms use BF16, 512 × 512 output, 20 steps and guidance 3.5. The runtime keeps idle components in host memory and moves each component to the accelerator as needed. [Adapter](https://huggingface.co/strangerzonehf/Flux-Animex-v2-LoRA/tree/a6efff529976ed297d5d81d4c8018c947cd9b637) · [Base weights](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev)

## Inference

```sh
bash tianyi/platforms/MLU_590/strangerzone_flux_animex_v2/run.sh --prompt 'an anime illustration of a bench beside a lake' --seed 42 --output /outputs/strangerzone_flux_animex_v2/bench.png
```

## Evaluation

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model strangerzone_flux_animex_v2
```

The archived GenEval scores over 100 prompts were 0.94375 on MLU590 and 0.91875 on A100.

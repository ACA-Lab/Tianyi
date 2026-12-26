# Ton618 Tarot Cards on MLU590

Ton618 is a tarot illustration LoRA for FLUX.1-dev. Diffusers 0.36.0 applies
the LoRA scaling when it converts the Kohya weights, so the adapter runs at
scale 1.0. The BF16 model uses one MLU590 with inactive components in host memory.

## Inference

Run from the repository root. The first run downloads
[FLUX.1-dev](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev) from
ModelScope and the [Ton618 LoRA](https://huggingface.co/prithivMLmods/Ton618-Tarot-Cards-Flux-LoRA/tree/f10e3197a2de8581ab3917dea9954b4248931bfd)
from Hugging Face. The [A100 configuration](../../../models/prithiv_flux_ton618_tarot/config.json)
uses 20 Euler steps at 512 × 512, guidance 3.5 and a 256-token limit.
The MLU adapter uses Philox to approximate the initial CUDA noise.

```bash
bash tianyi/platforms/MLU_590/prithiv_flux_ton618_tarot/run.sh \
    --prompt 'a tarot card with the moon over two towers' --seed 42 --output /outputs/prithiv_flux_ton618_tarot/moon.png
```

## Evaluation

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model prithiv_flux_ton618_tarot
```

[GenEval](../../../../evaluation/geneval/README.md) uses seeds 42–141. The CPU
scorer averages accuracy across 80 single-object and 20 two-object prompts
with equal weight per group. MLU590 scored **0.98750** and A100 **0.99375**.

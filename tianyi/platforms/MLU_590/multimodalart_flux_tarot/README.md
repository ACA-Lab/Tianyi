# FLUX Tarot v1 on MLU590

FLUX Tarot v1 is a LoRA for tarot card illustrations. It runs on FLUX.1-dev
in BF16. Diffusers moves each component to the MLU when needed and keeps
the other weights in host memory.

## Inference

Run from the repository root. The first run downloads
[FLUX.1-dev](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev)
from ModelScope and the [Tarot LoRA](https://huggingface.co/multimodalart/flux-tarot-v1/tree/d2700dd8c2956338a384c367ef2809b826cc81da)
from Hugging Face. The [A100 configuration](../../../models/multimodalart_flux_tarot/config.json)
sets the output to 512 × 768 with 20 Euler steps, guidance 3.5 and a 256-token limit.
The MLU adapter uses a Philox approximation of the initial CUDA noise.

```bash
bash tianyi/platforms/MLU_590/multimodalart_flux_tarot/run.sh \
    --prompt 'a tarot card of the sun above a walled garden' --seed 42 --output /outputs/multimodalart_flux_tarot/sun.png
```

## Evaluation

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model multimodalart_flux_tarot
```

[GenEval](../../../../evaluation/geneval/README.md) uses seeds 42–141.
The CPU scorer averages accuracy across 80 single-object and 20 two-object
prompts with equal weight per group. MLU590 scored **0.94375** and A100 **0.96875**.

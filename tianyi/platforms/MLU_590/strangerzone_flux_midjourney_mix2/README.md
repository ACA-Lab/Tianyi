# FLUX Midjourney Mix2 on MLU590

Midjourney Mix2 is a style LoRA for FLUX.1-dev. Diffusers loads the adapter
at its default scale of 1.0 after enabling model CPU offload. Each component
runs in BF16 on the MLU while the unused weights stay in host memory.

## Inference

Run from the repository root. The first run downloads
[FLUX.1-dev](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev)
from ModelScope and [Midjourney Mix2](https://huggingface.co/strangerzonehf/Flux-Midjourney-Mix2-LoRA/tree/6b6aaf586f83fd2093519fb62015a771c7aff240)
from Hugging Face. The [A100 configuration](../../../models/strangerzone_flux_midjourney_mix2/config.json)
uses 512 × 512, 20 Euler steps, guidance 3.5 and a 256-token limit.
The MLU adapter uses Philox to approximate the initial CUDA noise.

```bash
bash tianyi/platforms/MLU_590/strangerzone_flux_midjourney_mix2/run.sh \
    --prompt 'a lighthouse on a rocky island at sunrise' --seed 42 --output /outputs/strangerzone_flux_midjourney_mix2/coast.png
```

## Evaluation

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model strangerzone_flux_midjourney_mix2
```

[GenEval](../../../../evaluation/geneval/README.md) uses 100 prompts with seeds 42–141.
The CPU scorer gives equal weight to the 80 single-object and 20 two-object
prompts. Both platforms scored **0.99375**.

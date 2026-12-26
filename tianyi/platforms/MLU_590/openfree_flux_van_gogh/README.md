# FLUX Van Gogh on MLU590

This LoRA adds the swirling brushwork of Van Gogh's oil paintings to
FLUX.1-dev. The model runs in BF16 with the LoRA at scale 1.0. Diffusers
moves each component to the MLU as needed and offloads idle weights to the CPU.

## Inference

Run from the repository root. The first run fetches
[FLUX.1-dev](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev)
from ModelScope and the [Van Gogh LoRA](https://huggingface.co/openfree/van-gogh/tree/905a541539509f622c09e0b3ad1db3836d7eeb9f)
from Hugging Face. The [A100 configuration](../../../models/openfree_flux_van_gogh/config.json)
uses 20 Euler steps at 512 × 512, guidance 3.5 and a 256-token limit.
The MLU adapter approximates the initial CUDA noise with Philox.

```bash
bash tianyi/platforms/MLU_590/openfree_flux_van_gogh/run.sh \
    --prompt 'a wheat field under a swirling blue sky' --seed 42 --output /outputs/openfree_flux_van_gogh/field.png
```

## Evaluation

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model openfree_flux_van_gogh
```

[GenEval](../../../../evaluation/geneval/README.md) runs 100 prompts with seeds 42–141.
The CPU scorer averages accuracy for 80 single-object and 20 two-object prompts
with equal weight per group. MLU590 scored **0.96250** and A100 **0.95625**.

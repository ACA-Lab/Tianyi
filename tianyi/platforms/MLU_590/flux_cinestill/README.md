# FLUX CineStill on MLU590

The CineStill LoRA gives FLUX.1-dev images the color and glow of film
photography. Diffusers keeps inactive components in host memory and runs
the active component in BF16 on one MLU590.

## Inference

Run from the repository root. The first run downloads
[FLUX.1-dev](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev) from
ModelScope and the [CineStill LoRA](https://huggingface.co/adirik/flux-cinestill/tree/8019f0437cd7e5072d04bd6420200153c7f16394)
from Hugging Face. The [A100 configuration](../../../models/flux_cinestill/config.json)
uses 512 × 512, 20 Euler steps, guidance 3.5 and a 256-token limit.
The MLU adapter uses Philox to approximate the initial CUDA noise.

```bash
bash tianyi/platforms/MLU_590/flux_cinestill/run.sh \
    --prompt 'a diner lit by neon signs at dusk' --seed 42 --output /outputs/flux_cinestill/diner.png
```

## Evaluation

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model flux_cinestill
```

[GenEval](../../../../evaluation/geneval/README.md) runs the original prompts with seeds 42–141.
On MLU590 the CPU scorer accepted 79/80 single-object and 19/20 two-object
images. Mean accuracy was **0.96875** on MLU590 and **0.94375** on A100.

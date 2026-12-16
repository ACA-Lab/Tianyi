# Glif 90s Anime Art on MLU590

Glif’s 90s Anime Art LoRA gives FLUX.1-dev the look of hand-drawn animation.
The text encoders and denoiser use FP16, and the VAE decodes in FP32. On MLU590
the transformer computes attention in FP32 for 1,024 queries at a time. Each
block sees all image and text tokens before the result returns to FP16.

## Inference

Run from the repository root. The first run downloads
[FLUX.1-dev](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev) from ModelScope
and the [LoRA](https://huggingface.co/glif/90s-anime-art/tree/f2911653dc6175bd3b9d8e516e216165ccc7d84d)
from Hugging Face. The [shared settings](../../../models/glif_90s_anime/config.json)
use 28 steps at 1024 × 1024, guidance 3.5, a 256-token T5 limit and a CPU generator.

```bash
bash tianyi/platforms/MLU_590/glif_90s_anime/run.sh \
    --prompt 'a bicycle by the sea at sunset' --seed 42 --output /outputs/glif_90s_anime/bicycle.png
```

## Evaluation

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model glif_90s_anime
```

[GenEval](../../../../evaluation/geneval/README.md) uses 100 prompts with seeds
42–141. The CPU evaluator counted 75/80 single-object and 13/20 two-object
prompts as correct. Mean accuracy was **0.79375** on MLU590 and **0.82500** on A100.

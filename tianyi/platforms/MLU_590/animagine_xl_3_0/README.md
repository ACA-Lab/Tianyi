# Animagine XL 3.0 on MLU590

Animagine XL 3.0 is an SDXL model for anime illustrations. It runs in
FP16 on one MLU590 at 832 × 1216. The adapter uses a CPU approximation
of CUDA Philox for the initial noise and the 28 Euler Ancestral steps.

## Inference

Run from the repository root. The first run downloads the
[pinned weights](https://huggingface.co/cagliostrolab/animagine-xl-3.0/tree/d02fc0b0b01a6fbbe9bfca4db176c1f065663b2a)
from Hugging Face. The [A100 configuration](../../../models/animagine_xl_3_0/config.json)
sets guidance to 7 and supplies the negative prompt for version 3.0.

```bash
bash tianyi/platforms/MLU_590/animagine_xl_3_0/run.sh \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/animagine_xl_3_0/bench.png
```

## Evaluation

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model animagine_xl_3_0
```

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100 prompts
with seeds 42–141. The CPU scorer counted 79/80 single-object and 15/20
two-object matches on MLU590. Mean accuracy was **0.86875** on MLU590
and **0.86875** on A100.

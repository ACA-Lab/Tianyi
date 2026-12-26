# Animagine XL 3.1 on MLU590

Animagine XL 3.1 is an SDXL model for anime illustrations. It runs in
FP16 on one MLU590 at 832 × 1216. The adapter uses a CPU approximation
of CUDA Philox for the initial noise and the 28 Euler Ancestral steps.

## Inference

Run from the repository root. The first run downloads the
[pinned weights](https://huggingface.co/cagliostrolab/animagine-xl-3.1/tree/483f0c322568ed13697ed01dd0be07204746d12b)
from Hugging Face. The [A100 configuration](../../../models/animagine_xl_3_1/config.json)
sets guidance to 7 and supplies the negative prompt for version 3.1.

```bash
bash tianyi/platforms/MLU_590/animagine_xl_3_1/run.sh \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/animagine_xl_3_1/bench.png
```

## Evaluation

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model animagine_xl_3_1
```

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100 prompts
with seeds 42–141. The CPU scorer counted 78/80 single-object and 15/20
two-object matches on MLU590. Mean accuracy was **0.86250** on MLU590
and **0.83750** on A100.

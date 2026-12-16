# OpenDalle v1.1 on MLU590

OpenDalle v1.1 is an SDXL text-to-image model. It runs in FP16 on one
MLU590. The adapter reconstructs the initial noise and all 20 Euler
Ancestral draws with a CPU approximation of CUDA Philox.

## Inference

Run from the repository root. The first run downloads the
[pinned checkpoint](https://huggingface.co/dataautogpt3/OpenDalleV1.1/tree/0156da6857f31bece76ff5a847fe51bce0f81e0a)
from Hugging Face. The [A100 configuration](../../../models/open_dalle_v1_1/config.json)
sets the negative prompt, 768 × 768 resolution, 20 steps and guidance 7.

```bash
bash tianyi/platforms/MLU_590/open_dalle_v1_1/run.sh \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/open_dalle_v1_1/bench.png
```

## Evaluation

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model open_dalle_v1_1
```

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100 prompts
with seeds 42–141. The CPU scorer matched 80/80 single-object and 17/20
two-object prompts on MLU590. Mean accuracy was **0.92500** on MLU590
and **0.91875** on A100.

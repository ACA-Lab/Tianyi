# CommonCanvas XL-C on MLU590

CommonCanvas XL-C is an SDXL text-to-image model. It runs in FP16 on one
MLU590. The adapter reconstructs the initial noise and all 25 Euler
Ancestral draws with a CPU approximation of CUDA Philox.

## Inference

Run from the repository root. The first run downloads the
[pinned checkpoint](https://huggingface.co/common-canvas/CommonCanvas-XL-C/tree/6e5753ae3eebce4c841f5d49c060212cd03140ed)
from Hugging Face. The [A100 configuration](../../../models/common_canvas_xl_c/config.json)
sets the negative prompt, 768 × 768 resolution, 25 steps and guidance 7.

```bash
bash tianyi/platforms/MLU_590/common_canvas_xl_c/run.sh \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/common_canvas_xl_c/bench.png
```

## Evaluation

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model common_canvas_xl_c
```

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100 prompts
with seeds 42–141. The CPU scorer matched 73/80 single-object and 11/20
two-object prompts on MLU590. Mean accuracy was **0.73125** on MLU590
and **0.73750** on A100.

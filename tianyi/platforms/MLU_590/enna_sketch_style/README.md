# Enna Sketch Style on MLU590

Enna Sketch Style is a LoRA for drawing hand-sketched illustrations with
FLUX.1-dev. The adapter stays separate from the BF16 base model at its default
scale of 1.0. Diffusers moves each component to the MLU as needed.

## Inference

Run from the repository root. The first run fetches
[FLUX.1-dev](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev)
from ModelScope and [Enna Sketch Style](https://huggingface.co/alvdansen/enna-sketch-style/tree/f120eac0e62de08243931b1e53c220f8077c8cf4)
from Hugging Face. The [A100 settings](../../../models/enna_sketch_style/config.json)
use 512 × 512, 20 Euler steps, guidance 3.5 and a 256-token limit.
The MLU adapter approximates the initial CUDA noise with Philox.

```bash
bash tianyi/platforms/MLU_590/enna_sketch_style/run.sh \
    --prompt 'a pencil sketch of a fox curled up under a tree' --seed 42 --output /outputs/enna_sketch_style/fox.png
```

## Evaluation

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model enna_sketch_style
```

[GenEval](../../../../evaluation/geneval/README.md) uses seeds 42–141.
The CPU scorer accepted 79/80 single-object and 16/20 two-object images on
MLU590. Mean accuracy was **0.89375** on MLU590 and **0.86875** on A100.

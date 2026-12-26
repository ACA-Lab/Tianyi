# FLUX AWPortraitCN2 on MLU590

AWPortraitCN2 is a portrait photography LoRA for FLUX.1-dev. It runs in
BF16 on one MLU590 with model CPU offload. Diffusers uses the MLU random
generator and the same seeds as the A100 run.

## Inference

Run from the repository root. The first run downloads
[FLUX.1-dev](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev)
from ModelScope and [AWPortraitCN2](https://huggingface.co/Shakker-Labs/AWPortraitCN2/tree/b6752fb54d0539dd2775d921e6d9a7a3b081e176)
from Hugging Face. The [A100 configuration](../../../models/shakker_awportrait_cn2/config.json)
uses 512 × 512, 20 Euler steps, guidance 3.5 and a 256-token T5 limit.

```bash
bash tianyi/platforms/MLU_590/shakker_awportrait_cn2/run.sh \
    --prompt 'a portrait of a potter in a sunlit workshop' --seed 42 --output /outputs/shakker_awportrait_cn2/portrait.png
```

## Evaluation

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model shakker_awportrait_cn2
```

[GenEval](../../../../evaluation/geneval/README.md) uses seeds 42–141.
The CPU scorer accepted 78/80 single-object and 15/20 two-object images on
MLU590. Mean accuracy was **0.86250** on MLU590 and **0.84375** on A100.

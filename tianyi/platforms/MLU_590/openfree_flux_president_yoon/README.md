# FLUX President Yoon on MLU590

This portrait LoRA runs on FLUX.1-dev in BF16. Diffusers moves the active
component to the MLU and keeps idle weights in host memory. The pipeline uses
the native MLU random generator with the same seeds as A100.

## Inference

Run from the repository root. The first run downloads
[FLUX.1-dev](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev)
from ModelScope and the [portrait LoRA](https://huggingface.co/openfree/korea-president-yoon/tree/4d8532117c811eb0dc3296868fc34e903561b6af)
from Hugging Face. The [A100 configuration](../../../models/openfree_flux_president_yoon/config.json)
uses 512 × 512, 20 Euler steps, guidance 3.5 and a 256-token limit.

```bash
bash tianyi/platforms/MLU_590/openfree_flux_president_yoon/run.sh \
    --prompt 'a studio portrait of Yoon Suk Yeol' --seed 42 --output /outputs/openfree_flux_president_yoon/portrait.png
```

## Evaluation

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model openfree_flux_president_yoon
```

[GenEval](../../../../evaluation/geneval/README.md) uses seeds 42–141. The CPU
scorer accepted 77/80 single-object and 9/20 two-object images on MLU590.
Mean accuracy was **0.70625** against the official A100 score of **0.72500**.
Rescoring the original A100 images changed the verdict for prompt 96 (seed 137),
bringing that separate control score to 0.75000.

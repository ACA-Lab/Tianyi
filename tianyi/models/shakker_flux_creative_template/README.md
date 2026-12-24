# Creative Template for FLUX

This LoRA arranges four photographs around a central cartoon. Describe
the subject only. The launcher appends the layout instructions and merges
the adapter at strength 1.0 on the MLU.

## Inference

The launcher fetches FLUX.1-dev from ModelScope and the [LoRA](https://huggingface.co/Shakker-Labs/FLUX.1-dev-LoRA-One-Click-Creative-Template/tree/afbc18d632453e452a6baf0a0cc7bbd8a2d7e155)
from Hugging Face. It generates a 960 × 1280 image in BF16 with 24 steps,
guidance 3.5 and a maximum text length of 512 tokens.

```bash
bash tianyi/models/shakker_flux_creative_template/run.sh \
    --prompt 'a red bicycle outside a bakery' --seed 42 --output /outputs/shakker_flux_creative_template.png
```

## Evaluation

[GenEval](../../../evaluation/geneval) uses the first 100 prompts and seeds
42–141 with a CPU generator. For the paired comparison, add `--generate-only`
and score both image sets with the same MLU590 detector. On the MLU_590
branch, pass `--score-only outputs/shakker_flux_creative_template/geneval100` to
`python3 evaluation/geneval/evaluate_MLU590.py --model shakker_flux_creative_template`.

```bash
python3 evaluation/geneval/evaluate.py --model shakker_flux_creative_template
```

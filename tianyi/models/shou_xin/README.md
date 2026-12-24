# Shou Xin

Shou Xin is a pencil sketch LoRA for FLUX.1-dev. The launcher adds
`shou_xin, pencil sketch, ` before the prompt and uses strength 1.0.
Accept the adapter terms and run `hf auth login` on the host before use.

## Inference

The launcher fetches FLUX.1-dev from ModelScope and the [LoRA](https://huggingface.co/Datou1111/shou_xin/tree/5b6bd7c1f0f3dc4beb60cacf2068c4cdb7ed6310)
from Hugging Face. It generates a 512 × 512 image in BF16 with 20 steps,
guidance 3.5 and a maximum text length of 256 tokens.

```bash
bash tianyi/models/shou_xin/run.sh \
    --prompt 'a sparrow perched on a branch' --seed 42 --output /outputs/shou_xin.png
```

## Evaluation

[GenEval](../../../evaluation/geneval) uses the first 100 prompts and seeds
42–141 with a CPU generator. For the paired comparison, add `--generate-only`
and score both image sets with the same MLU590 detector. On the MLU_590
branch, pass `--score-only outputs/shou_xin/geneval100` to
`python3 evaluation/geneval/evaluate_MLU590.py --model shou_xin`.

```bash
python3 evaluation/geneval/evaluate.py --model shou_xin
```

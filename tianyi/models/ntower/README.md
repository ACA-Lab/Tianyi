# Namsan Tower for FLUX

This LoRA depicts N Seoul Tower and its surroundings on Namsan. The
launcher adds `namsan tower` at the end of each prompt and uses strength 1.0.

## Inference

The launcher fetches FLUX.1-dev from ModelScope and the [LoRA](https://huggingface.co/seawolf2357/ntower/tree/286feaf49a72bb784f3c5889aa56439aff248474)
from Hugging Face. It generates a 512 × 512 image in BF16 with 20 steps,
guidance 3.5 and a maximum text length of 256 tokens.

```bash
bash tianyi/models/ntower/run.sh \
    --prompt 'a night view of Seoul from a wooded hillside' --seed 42 --output /outputs/ntower.png
```

## Evaluation

[GenEval](../../../evaluation/geneval) uses the first 100 prompts and seeds
42–141 with a CPU generator. For the paired comparison, add `--generate-only`
and score both image sets with the same MLU590 detector. On the MLU_590
branch, pass `--score-only outputs/ntower/geneval100` to
`python3 evaluation/geneval/evaluate_MLU590.py --model ntower`.

```bash
python3 evaluation/geneval/evaluate.py --model ntower
```

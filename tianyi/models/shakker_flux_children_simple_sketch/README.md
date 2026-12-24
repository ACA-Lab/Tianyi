# Children's Simple Sketch for FLUX

This LoRA turns a scene into a simple children's drawing. The launcher adds
the prefix `sketched style,` and merges the adapter into FLUX.1-dev on the
MLU at strength 1.5.

## Inference

The launcher fetches FLUX.1-dev from ModelScope and the [LoRA](https://huggingface.co/Shakker-Labs/FLUX.1-dev-LoRA-Children-Simple-Sketch/tree/e71e7326cd798e27d3db3453c29f7428fc0318f2)
from Hugging Face. It generates a 1024 × 1024 image in BF16 with 24 steps,
guidance 3.5 and a maximum text length of 512 tokens.

```bash
bash tianyi/models/shakker_flux_children_simple_sketch/run.sh \
    --prompt 'a small sailboat on a lake' --seed 42 --output /outputs/shakker_flux_children_simple_sketch.png
```

## Evaluation

[GenEval](../../../evaluation/geneval) uses the first 100 prompts and seeds
42–141 with a CPU generator. For the paired comparison, add `--generate-only`
and score both image sets with the same MLU590 detector. On the MLU_590
branch, pass `--score-only outputs/shakker_flux_children_simple_sketch/geneval100` to
`python3 evaluation/geneval/evaluate_MLU590.py --model shakker_flux_children_simple_sketch`.

```bash
python3 evaluation/geneval/evaluate.py --model shakker_flux_children_simple_sketch
```

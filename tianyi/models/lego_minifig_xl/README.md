# LEGO Minifig XL

[LEGO Minifig XL](https://huggingface.co/nerijs/lego-minifig-xl) turns a description
into a minifigure scene. The launcher prefixes each prompt with `lego minifig of `
and applies the LoRA to SDXL Base 1.0 at strength 0.8. It uses 50 Euler steps
at 1024 × 1024 with guidance 7.5.

## Inference

Run from the repository root. The first run downloads the pinned files from
Hugging Face. Sampling starts from CPU noise and runs on one A100.

```bash
bash tianyi/models/lego_minifig_xl/run.sh --prompt 'a photo of a bench' \
    --seed 42 --output /outputs/lego_minifig_xl/bench.png
```

## Evaluation

[GenEval](../../../evaluation/geneval) uses the first 100 prompts with
seeds 42–141. Both platforms score the generated images on CPU.

```bash
python3 evaluation/geneval/evaluate.py --model lego_minifig_xl
```

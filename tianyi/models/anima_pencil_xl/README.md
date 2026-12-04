# Anima Pencil XL v5

The runner downloads the [v5 checkpoint](https://huggingface.co/bluepen5805/anima_pencil-XL/tree/d5cf6661bd6a7dbb18158b6e1d766a8dd7aa1a7e) and loads it with Diffusers on one A100. It generates 512 × 512 images in FP16 with 50 Euler steps, guidance 7.5 and a CPU-seeded generator.

```bash
bash tianyi/models/anima_pencil_xl/run.sh \
    --prompt "a photo of a bench" --seed 42 --output outputs/anima_pencil_xl/bench.png
```

The archived [GenEval100](../../../evaluation/geneval/README.md) run scored **0.8875**, with 78 of 80 single-object prompts and 16 of 20 two-object prompts correct.

```bash
python3 evaluation/geneval/evaluate.py --model anima_pencil_xl
```

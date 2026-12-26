# Anima Pencil XL v5 on MetaX C500

Anima Pencil XL v5 is an SDXL checkpoint for generating anime illustrations from text. The C500 launcher shares the A100 loader and produces 512 × 512 images in FP16 with 50 Euler steps, guidance 7.5, and a CPU-seeded generator. [Checkpoint](https://huggingface.co/bluepen5805/anima_pencil-XL/tree/d5cf6661bd6a7dbb18158b6e1d766a8dd7aa1a7e)

Use the shared C500 image and set `MUXI_RENDER_DEVICE` to your allocated render node. The launcher downloads the pinned checkpoint and SDXL configuration.

```sh
bash tianyi/platforms/MUXI_C500/anima_pencil_xl/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

GenEval uses the same 100 captions and seeds as A100. The archived C500 run scored **0.85**, with 80 of 80 single-object prompts and 14 of 20 two-object prompts correct. [GenEval protocol](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model anima_pencil_xl
```

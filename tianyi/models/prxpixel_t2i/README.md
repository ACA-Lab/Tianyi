# PRXPixel T2I

The A100 run used PRXPixel in BF16 with its native flow-matching scheduler and model CPU offload. It generated 1024 × 1024 images with 28 steps, guidance scale 5 and a seeded CUDA generator. [Model release](https://huggingface.co/Photoroom/prxpixel-t2i/tree/bcd5e63f072257a220c5d0ba039c97657398b1c2) · [Generation settings](config.json)

```bash
bash tianyi/models/prxpixel_t2i/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/prxpixel_t2i/bench.png
```

Run all 100 GenEval prompts from the repository root. The archived score was **0.975**, with 80 of 80 single-object prompts and 19 of 20 two-object prompts correct. [GenEval protocol](../../../evaluation/geneval/README.md)

```bash
python3 evaluation/geneval/evaluate.py --model prxpixel_t2i
```

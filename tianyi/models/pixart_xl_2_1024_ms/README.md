# PixArt-XL/2 1024 MS

Generate 512 × 512 images from text on one NVIDIA A100 using PixArt-XL/2 1024 MS. The archived run used FP16, 50 DPM-Solver multistep steps, guidance scale 7.5 and a seeded CPU generator. The pipeline kept its native resolution bins with caption cleaning disabled and returned each image at the requested dimensions. [Model release](https://huggingface.co/PixArt-alpha/PixArt-XL-2-1024-MS/tree/b89adadeccd9ead2adcb9fa2825d3fabec48d404) · [Generation settings](config.json)

```bash
bash tianyi/models/pixart_xl_2_1024_ms/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/pixart_xl_2_1024_ms/bench.png
```

Run all 100 GenEval prompts from the repository root. The archived score was **0.775**, with 80 of 80 single-object prompts and 11 of 20 two-object prompts correct. [GenEval protocol](../../../evaluation/geneval/README.md)

```bash
python3 evaluation/geneval/evaluate.py --model pixart_xl_2_1024_ms
```

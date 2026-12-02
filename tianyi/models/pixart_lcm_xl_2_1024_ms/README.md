# PixArt-LCM-XL/2 1024 MS

Generate 1024 × 1024 images from text on one NVIDIA A100 using PixArt-LCM-XL/2 1024 MS. The archived run used FP16, 4 LCM steps, guidance scale 0.0 and a seeded CPU generator. The pipeline kept its native resolution bins and returned each image at the requested dimensions. [Model release](https://huggingface.co/PixArt-alpha/PixArt-LCM-XL-2-1024-MS/tree/e153060b10990994d2ed31304b3224da47fbd740) · [Generation settings](config.json)

```bash
bash tianyi/models/pixart_lcm_xl_2_1024_ms/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/pixart_lcm_xl_2_1024_ms/bench.png
```

Run all 100 GenEval prompts from the repository root. The archived score was **0.66875**, with 75 of 80 single-object prompts and 8 of 20 two-object prompts correct. [GenEval protocol](../../../evaluation/geneval/README.md)

```bash
python3 evaluation/geneval/evaluate.py --model pixart_lcm_xl_2_1024_ms
```

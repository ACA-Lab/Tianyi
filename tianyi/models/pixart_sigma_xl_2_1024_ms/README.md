# PixArt-Sigma XL/2 1024 MS

Generate 512 × 512 images from text on one NVIDIA A100 using PixArt-Sigma XL/2 1024 MS. The archived run used FP16, 50 DPM-Solver multistep steps, guidance scale 7.5 and a seeded CPU generator. The pipeline kept its native resolution bins and returned each image at the requested dimensions. [Model release](https://huggingface.co/PixArt-alpha/PixArt-Sigma-XL-2-1024-MS/tree/e102b3591cc82e97071b8b4cb90d834d0c487207) · [Generation settings](config.json)

```bash
bash tianyi/models/pixart_sigma_xl_2_1024_ms/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/pixart_sigma_xl_2_1024_ms/bench.png
```

Run all 100 GenEval prompts from the repository root. The archived score was **0.81875**, with 79 of 80 single-object prompts and 13 of 20 two-object prompts correct. [GenEval protocol](../../../evaluation/geneval/README.md)

```bash
python3 evaluation/geneval/evaluate.py --model pixart_sigma_xl_2_1024_ms
```

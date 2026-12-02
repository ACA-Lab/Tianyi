# Cornflower v7

The archived A100 run used the released single-file checkpoint, its VAE and a separate CLIP encoder. It produced 640 × 960 images in FP16 with 20 DPM2 ancestral steps on the Karras schedule, guidance scale 7, CLIP skip 2 and a seeded CUDA generator. [Model release](https://huggingface.co/Toooajk/Cornflower_v7/tree/19b16123e55ddac20562e551f355a72926c189e6) · [Generation settings](config.json)

```bash
bash tianyi/models/cornflower_v7/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/cornflower_v7/bench.png
```

Run all 100 GenEval prompts from the repository root. The archived score was **0.5875**, with 66 of 80 single-object prompts and 7 of 20 two-object prompts correct. [GenEval protocol](../../../evaluation/geneval/README.md)

```bash
python3 evaluation/geneval/evaluate.py --model cornflower_v7
```

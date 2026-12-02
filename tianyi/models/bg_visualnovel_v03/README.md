# BG Visual Novel v0.3

The archived A100 run loaded the released Diffusers UNet, CLIP text encoder, VAE and PNDM scheduler. It generated 512 × 512 images in FP16 with 50 steps, guidance scale 7.5, an empty negative prompt and a seeded CPU generator. [Model release](https://huggingface.co/vinesmsuic/bg-visualnovel-v03/tree/4fe98d1d8d6b0b518fe40023e1c5c06e171edaa6) · [Generation settings](config.json)

```bash
bash tianyi/models/bg_visualnovel_v03/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/bg_visualnovel_v03/bench.png
```

Run all 100 GenEval prompts from the repository root. The archived score was **0.55**, with 64 of 80 single-object prompts and 6 of 20 two-object prompts correct. [GenEval protocol](../../../evaluation/geneval/README.md)

```bash
python3 evaluation/geneval/evaluate.py --model bg_visualnovel_v03
```

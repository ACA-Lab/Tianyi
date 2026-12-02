# PaperCutCraft v1

The archived A100 run loaded the released Diffusers UNet, CLIP text encoder, VAE and DDIM scheduler. It generated 512 × 512 images in FP16 with 50 steps, guidance scale 7.5, an empty negative prompt and a seeded CPU generator. [Model release](https://huggingface.co/OlafII/papercutcraft-v1/tree/b17b76ceeba7c73dea8b92ee3e457bdda916532f) · [Generation settings](config.json)

```bash
bash tianyi/models/papercutcraft_v1/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/papercutcraft_v1/bench.png
```

Run all 100 GenEval prompts from the repository root. The archived score was **0.69375**, with 79 of 80 single-object prompts and 8 of 20 two-object prompts correct. [GenEval protocol](../../../evaluation/geneval/README.md)

```bash
python3 evaluation/geneval/evaluate.py --model papercutcraft_v1
```

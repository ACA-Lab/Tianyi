# ArtiWaifu Diffusion 1.0

The archived A100 run used the two SDXL text encoders and the checkpoint's Euler scheduler. It generated 512 × 512 images in FP16 with 50 steps, guidance scale 7.5, an empty negative prompt and a seeded CPU generator. [Model release](https://huggingface.co/Eugeoter/artiwaifu-diffusion-1.0/tree/1ac12923bda2291cfce023144efef23453cbeb96) · [Generation settings](config.json)

```bash
bash tianyi/models/artiwaifu_diffusion_1_0/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/artiwaifu_diffusion_1_0/bench.png
```

Run all 100 GenEval prompts from the repository root. The archived score was **0.7375**, with 74 of 80 single-object prompts and 11 of 20 two-object prompts correct. [GenEval protocol](../../../evaluation/geneval/README.md)

```bash
python3 evaluation/geneval/evaluate.py --model artiwaifu_diffusion_1_0
```

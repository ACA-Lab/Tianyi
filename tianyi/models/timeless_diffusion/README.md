# Timeless Diffusion

The archived A100 run used the released Stable Diffusion components and PNDM scheduler. It generated 512 × 512 images in 50 steps with guidance scale 7.5, an empty negative prompt and a seeded CPU generator. The UNet, CLIP encoder and VAE ran in FP16. [Model release](https://huggingface.co/wavymulder/timeless-diffusion/tree/d0854bb394085c8dec3504a8f85bf69d2e370f40) · [Generation settings](config.json)

```bash
bash tianyi/models/timeless_diffusion/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/timeless_diffusion/bench.png
```

Run all 100 GenEval prompts from the repository root. The archived score was **0.55**, with 76 of 80 single-object prompts and 3 of 20 two-object prompts correct. [GenEval protocol](../../../evaluation/geneval/README.md)

```bash
python3 evaluation/geneval/evaluate.py --model timeless_diffusion
```

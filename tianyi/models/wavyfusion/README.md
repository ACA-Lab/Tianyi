# WavyFusion

The archived A100 run used the released Stable Diffusion components and PNDM scheduler. It generated 512 × 512 images in 50 steps with guidance scale 7.5, an empty negative prompt and a seeded CPU generator. The UNet, CLIP encoder and VAE ran in FP16. [Model release](https://huggingface.co/wavymulder/wavyfusion/tree/32abe8d6dd1f6eede50f76cbd9487037edbd7c08) · [Generation settings](config.json)

```bash
bash tianyi/models/wavyfusion/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/wavyfusion/bench.png
```

Run all 100 GenEval prompts from the repository root. The archived score was **0.66875**, with 75 of 80 single-object prompts and 8 of 20 two-object prompts correct. [GenEval protocol](../../../evaluation/geneval/README.md)

```bash
python3 evaluation/geneval/evaluate.py --model wavyfusion
```

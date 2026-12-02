# LCM Dreamshaper v7

The archived 100-prompt A100 benchmark ran the released latent consistency pipeline with its LCM scheduler, 50 steps, guidance scale 7.5 and 512 × 512 outputs. The CLIP encoder and UNet ran in FP16, with FP32 latent decoding and a seeded CPU generator. [Model release](https://huggingface.co/SimianLuo/LCM_Dreamshaper_v7/tree/a85df6a8bd976cdd08b4fd8f3b73f229c9e54df5) · [Generation settings](config.json)

```bash
bash tianyi/models/lcm_dreamshaper_v7/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/lcm_dreamshaper_v7/bench.png
```

Run all 100 GenEval prompts from the repository root. The archived score was **0.7875**, with 78 of 80 single-object prompts and 12 of 20 two-object prompts correct. [GenEval protocol](../../../evaluation/geneval/README.md)

```bash
python3 evaluation/geneval/evaluate.py --model lcm_dreamshaper_v7
```

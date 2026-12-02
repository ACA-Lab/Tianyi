# Stable Diffusion 3.5 Medium Turbo

The archived A100 run used the complete FP16 pipeline with two CLIP encoders and T5. It produced 1024 × 1024 images in 28 steps with the FlowMatch Euler scheduler (shift 3), guidance scale 4.5 and a seeded CPU generator. [Model release](https://huggingface.co/tensorart/stable-diffusion-3.5-medium-turbo/tree/e89195b004b3fb37c1ca7c6be91ff0114b7ccf38) · [Generation settings](config.json)

```bash
bash tianyi/models/sd_3_5_medium_turbo/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/sd_3_5_medium_turbo/bench.png
```

Run all 100 GenEval prompts from the repository root. The archived score was **0.91875**, with 79 of 80 single-object prompts and 17 of 20 two-object prompts correct. [GenEval protocol](../../../evaluation/geneval/README.md)

```bash
python3 evaluation/geneval/evaluate.py --model sd_3_5_medium_turbo
```

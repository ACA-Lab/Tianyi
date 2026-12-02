# Runway Stable Diffusion v1.5

The archived A100 run used the EMA-only Stable Diffusion v1.5 checkpoint, a separate CLIP encoder and the Stable Diffusion v1 configuration. It generated 512 × 512 images in FP16 with 50 PNDM steps, guidance scale 7.5, an empty negative prompt and a seeded CPU generator. [Model release](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5/tree/451f4fe16113bff5a5d2269ed5ad43b0592e9a14) · [Generation settings](config.json)

```bash
bash tianyi/models/runway_stable_diffusion_v1_5/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/runway_stable_diffusion_v1_5/bench.png
```

Run all 100 GenEval prompts from the repository root. The archived score was **0.6625**, with 78 of 80 single-object prompts and 7 of 20 two-object prompts correct. [GenEval protocol](../../../evaluation/geneval/README.md)

```bash
python3 evaluation/geneval/evaluate.py --model runway_stable_diffusion_v1_5
```

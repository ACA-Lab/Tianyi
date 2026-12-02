# Poolsuite Diffusion

The archived A100 run loaded the released Diffusers components in FP16. It generated 512 × 512 images with the PNDM scheduler, 50 steps, guidance scale 7.5, an empty negative prompt and a seeded CPU generator. [Model release](https://huggingface.co/prompthero/poolsuite-diffusion/tree/a4f4364c58fb60852c265a67b3f16786be86bed7) · [Generation settings](config.json)

```bash
bash tianyi/models/poolsuite_diffusion/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/poolsuite_diffusion/bench.png
```

Run all 100 GenEval prompts from the repository root. The archived score was **0.65625**, with 77 of 80 single-object prompts and 7 of 20 two-object prompts correct. [GenEval protocol](../../../evaluation/geneval/README.md)

```bash
python3 evaluation/geneval/evaluate.py --model poolsuite_diffusion
```

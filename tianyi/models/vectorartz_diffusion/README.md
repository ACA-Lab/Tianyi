# Vectorartz Diffusion

The archived A100 run loaded the released Diffusers checkpoint in FP16 and selected Euler ancestral sampling using its scheduler configuration. It generated 512 × 512 images with 25 steps, guidance scale 7.5, an empty negative prompt and a seeded CUDA generator. [Model release](https://huggingface.co/coder119/Vectorartz_Diffusion/tree/3485339290993cf67cc4101c1e0fc03b72be3e78) · [Generation settings](config.json)

```bash
bash tianyi/models/vectorartz_diffusion/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/vectorartz_diffusion/bench.png
```

Run all 100 GenEval prompts from the repository root. The archived score was **0.6625**, with 78 of 80 single-object prompts and 7 of 20 two-object prompts correct. [GenEval protocol](../../../evaluation/geneval/README.md)

```bash
python3 evaluation/geneval/evaluate.py --model vectorartz_diffusion
```

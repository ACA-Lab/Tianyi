# Valorant Diffusion

The archived A100 benchmark used the published Diffusers pipeline in FP16. It generated 512 × 512 images with 50 PNDM steps, guidance scale 7.5, an empty negative prompt and a seeded CPU generator. [Model release](https://huggingface.co/ItsJayQz/Valorant_Diffusion/tree/0e3bc58736c7c0a54d080b5c20f22bf90b9c3d5f) · [Generation settings](config.json)

```bash
bash tianyi/models/valorant_diffusion/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/valorant_diffusion/bench.png
```

Run all 100 GenEval prompts from the repository root. The archived score was **0.70625**, with 77 of 80 single-object prompts and 9 of 20 two-object prompts correct. [GenEval protocol](../../../evaluation/geneval/README.md)

```bash
python3 evaluation/geneval/evaluate.py --model valorant_diffusion
```

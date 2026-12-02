# RainierMix

The archived A100 run loaded the released Diffusers checkpoint in FP16 and decoded its latents in FP32. It generated 512 × 512 images with 20 PNDM steps, guidance scale 7.5 and a seeded CUDA generator. [Model release](https://huggingface.co/Hemlok/RainierMix/tree/46f8c7f9d4fc343ed31cc3411cca43c65b78f3d9) · [Generation settings](config.json)

```bash
bash tianyi/models/rainier_mix/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/rainier_mix/bench.png
```

Run all 100 GenEval prompts from the repository root. The archived score was **0.6875**, with 74 of 80 single-object prompts and 9 of 20 two-object prompts correct. [GenEval protocol](../../../evaluation/geneval/README.md)

```bash
python3 evaluation/geneval/evaluate.py --model rainier_mix
```

# RainierMix

The A100 run loaded the released Diffusers checkpoint in FP16 and decoded its latents in FP32. It generated 512 × 512 images with 50 DDIM steps, guidance 7.5, CLIP skip 2 and CPU seeds. [Model release](https://huggingface.co/Hemlok/RainierMix/tree/46f8c7f9d4fc343ed31cc3411cca43c65b78f3d9) · [Generation settings](config.json)

```bash
bash tianyi/models/rainier_mix/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/rainier_mix/bench.png
```

Run all 100 GenEval prompts from the repository root. The A100 retest scored **0.76250**. [GenEval protocol](../../../evaluation/geneval/README.md)

```bash
python3 evaluation/geneval/evaluate.py --model rainier_mix
```

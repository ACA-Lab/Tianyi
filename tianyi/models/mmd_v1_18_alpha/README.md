# MMD V1-18 Model Merge Alpha

The A100 run used the full Model Merge Alpha checkpoint, with its embedded UNet, CLIP encoder and VAE in FP32. It generated 512 × 512 images with 30 DPM-Solver++ steps, Karras sigmas, guidance scale 7, CLIP skip 1 and a CUDA generator. The fixed negative prompt was “blurry, deformed, text, watermark”. [Model release](https://huggingface.co/ShinCore/MMDv1-18/tree/b59fdc373d2d125b371e376ff6039c75d9dd083c) · [Generation settings](config.json)

```bash
bash tianyi/models/mmd_v1_18_alpha/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/mmd_v1_18_alpha/bench.png
```

Run all 100 GenEval prompts from the repository root. The archived score was **0.4625**, with 70 of 80 single-object prompts and 1 of 20 two-object prompts correct. [GenEval protocol](../../../evaluation/geneval/README.md)

```bash
python3 evaluation/geneval/evaluate.py --model mmd_v1_18_alpha
```

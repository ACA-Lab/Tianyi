# SegMoE SD 4×2 v0

The A100 benchmark used SegMoE’s four-expert UNet with top-two routing and the model’s own combined weights. It generated 512 × 512 images in 50 DDPM steps with guidance scale 7.5, a seeded CPU generator, FP16 denoising and FP32 VAE decoding. [Model release](https://huggingface.co/segmind/SegMoE-SD-4x2-v0/tree/7a7d12be3031ff5c844c77d695bbe1af036e7b8c) · [SegMoE implementation](https://pypi.org/project/segmoe/0.0.4/) · [Generation settings](config.json)

```bash
bash tianyi/models/segmoe_sd_4x2_v0/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/segmoe_sd_4x2_v0/bench.png
```

Run all 100 GenEval prompts from the repository root. The archived score was **0.81875**, with 79 of 80 single-object prompts and 13 of 20 two-object prompts correct. [GenEval protocol](../../../evaluation/geneval/README.md)

```bash
python3 evaluation/geneval/evaluate.py --model segmoe_sd_4x2_v0
```

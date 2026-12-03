# SiT-XL/2 Internal Guidance

Generate 256 × 256 ImageNet samples using the author’s EMA checkpoint, 250 SDE steps, CFG 1.35, internal guidance 1.4, and the EMA VAE. The launcher uses one A100. The archived run distributed independent seeded samples across eight A100s. [Author code](https://github.com/CVL-UESTC/Internal-Guidance) · [Weights](https://huggingface.co/CVLUESTC/Internal-Guidance)

```sh
GPU_ID=0 bash tianyi/models/sit_xl_internal_guidance/run.sh --class-labels 0 10 20 --seed 42 --output-dir /outputs/sit_xl_internal_guidance
```

The archived run used one sample for each label from 0 through 990 in steps of 10. Clean-FID FID was **160.27966542951353** and KID was **0.004054240333017629**. [Evaluation](../../../evaluation/imagenet_class_fid/README.md)

```sh
GPU_ID=0 python3 evaluation/imagenet_class_fid/evaluate.py --model sit_xl_internal_guidance
```

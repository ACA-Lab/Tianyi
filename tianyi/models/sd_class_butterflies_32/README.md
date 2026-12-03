# SD Class Butterflies 32

This unconditional DDPM samples images in FP32 with 1,000 denoising steps and a per-image CUDA generator. The A100 run sampled all 100 native 32 × 32 images in one batch. [Checkpoint](https://huggingface.co/ubermenchh/sd-class-butterflies-32/tree/49bab4096b5385554b1534c2b95fd520c4475f8f)

```sh
bash tianyi/models/sd_class_butterflies_32/run.sh --seed 42 --output-dir /outputs/sd_class_butterflies_32
python3 evaluation/butterfly/evaluate.py --model sd_class_butterflies_32
```

Seeds 42–141 were compared with 70 Hoyal Cuthill test images resized with Lanczos. Clean-FID was **324.767036** and polynomial KID was **0.333505**. [Evaluation](../../../evaluation/butterfly/README.md)

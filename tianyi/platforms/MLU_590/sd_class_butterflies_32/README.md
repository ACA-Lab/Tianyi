# SD Class Butterflies 32 on MLU590

SD Class Butterflies 32 generates 32×32 butterfly images using DDPM. The evaluation uses one batch of 100 on each platform, with a separate seed for each image. [Checkpoint](https://huggingface.co/ubermenchh/sd-class-butterflies-32/tree/49bab4096b5385554b1534c2b95fd520c4475f8f)

```bash
bash tianyi/platforms/MLU_590/sd_class_butterflies_32/run.sh --seed 42 --count 1 --output-dir /outputs/sd_class_butterflies_32
```

```bash
python3 evaluation/butterfly/evaluate_MLU590.py --model sd_class_butterflies_32
```

Clean-FID and KID use the 70 Imageomics test images, resized to 32×32 with Lanczos interpolation. [Dataset and scoring](../../../../evaluation/butterfly/README.md)

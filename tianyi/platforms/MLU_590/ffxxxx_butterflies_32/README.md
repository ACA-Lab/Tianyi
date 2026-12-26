# ffxxxx Butterflies 32 on MLU590

This DDPM generates 32×32 butterfly images from seeded noise. It shares the published checkpoint and 1,000-step FP32 sampler with the A100 entry point. [Checkpoint](https://huggingface.co/ffxxxx/sd-class-butterflies-32/tree/d4844bf42106cd7bb0b6875e868eea3a748a5057)

```bash
bash tianyi/platforms/MLU_590/ffxxxx_butterflies_32/run.sh --seed 42 --count 1 --output-dir /outputs/ffxxxx_butterflies_32
```

```bash
python3 evaluation/butterfly/evaluate_MLU590.py --model ffxxxx_butterflies_32
```

Clean-FID and KID compare 100 generated images with the 70 Imageomics test images resized to 32×32 with bicubic interpolation. [Dataset and scoring](../../../../evaluation/butterfly/README.md)

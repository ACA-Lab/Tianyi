# herooooooooo Butterflies 32 on MLU590

This DDPM generates 32×32 butterfly images from noise. A100 and MLU590 use the same checkpoint and sample for 1,000 steps in FP32. [Checkpoint](https://huggingface.co/herooooooooo/sd-class-butterflies-32/tree/01cb4c61b8f0a8cb9e93fc0f751fd4650cf54144)

```bash
bash tianyi/platforms/MLU_590/herooooooooo_butterflies_32/run.sh --seed 42 --count 1 --output-dir /outputs/herooooooooo_butterflies_32
```

```bash
python3 evaluation/butterfly/evaluate_MLU590.py --model herooooooooo_butterflies_32
```

Clean-FID and KID use 100 outputs and 70 Imageomics test images resized to 32×32 with bicubic interpolation. [Dataset and scoring](../../../../evaluation/butterfly/README.md)

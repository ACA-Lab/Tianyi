# Hongyu Butterflies 32 on MLU590

Hongyu Butterflies 32 is an unconditional DDPM for 32×32 butterfly images. The sampler uses the published checkpoint, FP32 and 1,000 denoising steps on both platforms. [Checkpoint](https://huggingface.co/Hongyu12123/sd-class-butterflies-32/tree/5f1444f62ca8e25a79cade85232a84c957f36b75)

```bash
bash tianyi/platforms/MLU_590/hongyu_butterflies_32/run.sh --seed 42 --count 1 --output-dir /outputs/hongyu_butterflies_32
```

```bash
python3 evaluation/butterfly/evaluate_MLU590.py --model hongyu_butterflies_32
```

Clean-FID and KID use 100 generated images and the 70 Imageomics test images resized to 32×32 with bicubic interpolation. [Dataset and scoring](../../../../evaluation/butterfly/README.md)

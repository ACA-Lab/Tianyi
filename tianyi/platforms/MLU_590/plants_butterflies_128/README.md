# Plants Butterflies 128 on MLU590

Plants Butterflies is an unconditional diffusion model for butterfly images. The published checkpoint generates 128×128 images. Both platforms use 1,000 FP32 DDPM steps. [Checkpoint](https://huggingface.co/Plants/sd-class-butterflies-32/tree/5528ad3cb630b09e2a3087ea32e1cd34bf9539c6)

```bash
bash tianyi/platforms/MLU_590/plants_butterflies_128/run.sh --seed 42 --count 1 --output-dir /outputs/plants_butterflies_128
```

```bash
python3 evaluation/butterfly/evaluate_MLU590.py --model plants_butterflies_128
```

Clean-FID and KID compare 100 outputs with 70 Imageomics test images prepared at 128×128 using bicubic interpolation. [Dataset and scoring](../../../../evaluation/butterfly/README.md)

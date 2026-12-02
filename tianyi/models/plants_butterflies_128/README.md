# Plants/sd-class-butterflies-32

M001550 generates 128 × 128 butterfly images from CUDA noise. This unconditional diffusion model uses its published float32 U-Net and DDPM scheduler for 1,000 steps. The archived generation used batches of 1. [Checkpoint](https://huggingface.co/Plants/sd-class-butterflies-32/tree/5528ad3cb630b09e2a3087ea32e1cd34bf9539c6)

```bash
bash tianyi/models/plants_butterflies_128/run.sh --seed 42 --count 1 --output-dir outputs/plants_butterflies_128
python3 evaluation/butterfly/evaluate.py --model plants_butterflies_128
```

The archived evaluation generated 100 images on one NVIDIA A100 using seeds 42–141 and compared them with 70 Imageomics test specimens. Clean-FID was **391.16533817945907** and polynomial KID was **0.4700542056309615**. The comparison used reference images resized to 128 × 128 with RGB bicubic interpolation, a CPU scoring batch of 8 and NumPy seed 0 for KID. [Evaluation protocol](../../../evaluation/butterfly/README.md)

# herooooooooo/sd-class-butterflies-32

M000811 generates 32 × 32 butterfly images from CUDA noise. This unconditional diffusion model uses its published float32 U-Net and DDPM scheduler for 1,000 steps. The archived generation used batches of 1. [Checkpoint](https://huggingface.co/herooooooooo/sd-class-butterflies-32/tree/01cb4c61b8f0a8cb9e93fc0f751fd4650cf54144)

```bash
bash tianyi/models/herooooooooo_butterflies_32/run.sh --seed 42 --count 1 --output-dir outputs/herooooooooo_butterflies_32
python3 evaluation/butterfly/evaluate.py --model herooooooooo_butterflies_32
```

The archived evaluation generated 100 images on one NVIDIA A100 using seeds 42–141 and compared them with 70 Imageomics test specimens. Clean-FID was **273.3105927740214** and polynomial KID was **0.2564425979681954**. The comparison used reference images resized to 32 × 32 with RGB bicubic interpolation, a CPU scoring batch of 8 and NumPy seed 0 for KID. [Evaluation protocol](../../../evaluation/butterfly/README.md)

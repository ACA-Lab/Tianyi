# Hongyu12123/sd-class-butterflies-32

M000825 generates 32 × 32 butterfly images from CUDA noise. This unconditional diffusion model uses its published float32 U-Net and DDPM scheduler for 1,000 steps. The archived generation used batches of 1. [Checkpoint](https://huggingface.co/Hongyu12123/sd-class-butterflies-32/tree/5f1444f62ca8e25a79cade85232a84c957f36b75)

```bash
bash tianyi/models/hongyu_butterflies_32/run.sh --seed 42 --count 1 --output-dir outputs/hongyu_butterflies_32
python3 evaluation/butterfly/evaluate.py --model hongyu_butterflies_32
```

The archived evaluation generated 100 images on one NVIDIA A100 using seeds 42–141 and compared them with 70 Imageomics test specimens. Clean-FID was **340.5316866670014** and polynomial KID was **0.36247502469567994**. The comparison used reference images resized to 32 × 32 with RGB bicubic interpolation, a CPU scoring batch of 8 and NumPy seed 0 for KID. [Evaluation protocol](../../../evaluation/butterfly/README.md)

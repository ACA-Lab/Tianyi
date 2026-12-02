# ffxxxx/sd-class-butterflies-32

M000655 generates 32 × 32 butterfly images from CUDA noise. This unconditional diffusion model uses its published float32 U-Net and DDPM scheduler for 1,000 steps. The archived generation used batches of 1. [Checkpoint](https://huggingface.co/ffxxxx/sd-class-butterflies-32/tree/d4844bf42106cd7bb0b6875e868eea3a748a5057)

```bash
bash tianyi/models/ffxxxx_butterflies_32/run.sh --seed 42 --count 1 --output-dir outputs/ffxxxx_butterflies_32
python3 evaluation/butterfly/evaluate.py --model ffxxxx_butterflies_32
```

The archived evaluation generated 100 images on one NVIDIA A100 using seeds 42–141 and compared them with 70 Imageomics test specimens. Clean-FID was **336.8129052119012** and polynomial KID was **0.3554399168261055**. The comparison used reference images resized to 32 × 32 with RGB bicubic interpolation, a CPU scoring batch of 8 and NumPy seed 0 for KID. [Evaluation protocol](../../../evaluation/butterfly/README.md)

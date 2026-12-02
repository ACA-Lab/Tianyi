# nileshsy/sd-class-butterflies-64_new

M001344 generates 64 × 64 butterfly images from CUDA noise. This unconditional diffusion model uses its published float32 U-Net and DDPM scheduler for 1,000 steps. The archived generation used batches of 4. [Checkpoint](https://huggingface.co/nileshsy/sd-class-butterflies-64_new/tree/f7d0a4bb2c00005a850670240920911707422ebb)

```bash
bash tianyi/models/nileshsy_butterflies_64/run.sh --seed 42 --count 1 --output-dir outputs/nileshsy_butterflies_64
python3 evaluation/butterfly/evaluate.py --model nileshsy_butterflies_64
```

The archived evaluation generated 100 images on one NVIDIA A100 using seeds 42–141 and compared them with 70 Imageomics test specimens. Clean-FID was **204.99037037121525** and polynomial KID was **0.15783072884894456**. The comparison used the original 128 × 128 reference PNGs, a CPU scoring batch of 32 and NumPy seed 42 for KID. [Evaluation protocol](../../../evaluation/butterfly/README.md)

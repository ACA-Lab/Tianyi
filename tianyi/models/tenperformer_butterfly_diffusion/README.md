# tenperformer/butterfly_gen_model_diffusion

M002056 generates 128 × 128 butterfly images from CUDA noise. This unconditional diffusion model uses its published float32 U-Net and DDPM scheduler for 1,000 steps. The archived generation used batches of 4. [Checkpoint](https://huggingface.co/tenperformer/butterfly_gen_model_diffusion/tree/2b0b7c1ce6783f45e8af9ba0a1f96a5084c64f81)

```bash
bash tianyi/models/tenperformer_butterfly_diffusion/run.sh --seed 42 --count 1 --output-dir outputs/tenperformer_butterfly_diffusion
python3 evaluation/butterfly/evaluate.py --model tenperformer_butterfly_diffusion
```

The archived evaluation generated 100 images on one NVIDIA A100 using seeds 42–141 and compared them with 70 Imageomics test specimens. Clean-FID was **228.15971551406903** and polynomial KID was **0.21708794732397035**. The comparison used the original 128 × 128 reference PNGs, a CPU scoring batch of 32 and NumPy seed 42 for KID. [Evaluation protocol](../../../evaluation/butterfly/README.md)

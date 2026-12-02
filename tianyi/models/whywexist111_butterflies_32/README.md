# whywexist111/whywexist111-buterfiles-32

M002240 generates 32 × 32 butterfly images from CUDA noise. This unconditional diffusion model uses its published float32 U-Net and DDPM scheduler for 1,000 steps. The archived generation used batches of 4. [Checkpoint](https://huggingface.co/whywexist111/whywexist111-buterfiles-32/tree/1a17ec0743742b3641261641cb555b0c1fe1f6d0)

```bash
bash tianyi/models/whywexist111_butterflies_32/run.sh --seed 42 --count 1 --output-dir outputs/whywexist111_butterflies_32
python3 evaluation/butterfly/evaluate.py --model whywexist111_butterflies_32
```

The archived evaluation generated 100 images on one NVIDIA A100 using seeds 42–141 and compared them with 70 Imageomics test specimens. Clean-FID was **365.1672497245498** and polynomial KID was **0.39752453208185445**. The comparison used the original 128 × 128 reference PNGs, a CPU scoring batch of 32 and NumPy seed 42 for KID. [Evaluation protocol](../../../evaluation/butterfly/README.md)

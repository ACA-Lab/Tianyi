# ceyda/butterfly_cropped_uniq1K_512

M000338 generates 512 × 512 butterfly images from CUDA noise. The HugGAN LightweightGAN generator maps a 256-value Gaussian latent vector to one RGB image. [Checkpoint](https://huggingface.co/ceyda/butterfly_cropped_uniq1K_512/tree/3de0a5868dd44dc17e98375ecdc79ca4b83be95d)

```bash
bash tianyi/models/ceyda_butterfly_gan/run.sh --seed 42 --count 1 --output-dir outputs/ceyda_butterfly_gan
python3 evaluation/butterfly/evaluate.py --model ceyda_butterfly_gan
```

The archived evaluation generated 100 images on one NVIDIA A100 using seeds 42–141 and compared them with 70 Imageomics test specimens. Clean-FID was **191.13469759004994** and polynomial KID was **0.16910517670553277**. The comparison used reference images resized to 512 × 512 with RGB bicubic interpolation, a CPU scoring batch of 8 and NumPy seed 0 for KID. [Evaluation protocol](../../../evaluation/butterfly/README.md)

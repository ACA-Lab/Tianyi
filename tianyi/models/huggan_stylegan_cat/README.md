# huggan/stylegan_cat256

M000853 generates unconditional 256 × 256 cat images with the GenForce StyleGAN generator, 512-dimensional Gaussian latents, truncation strength 0.7 over its first eight layers, and the archived fixed-noise argument. [Frozen checkpoint](https://huggingface.co/huggan/stylegan_cat256/tree/65dc0c478431e511ffd6e53841af116d4a3c1f87)

```bash
bash tianyi/models/huggan_stylegan_cat/run.sh --seed 42 --count 1 --output-dir outputs/huggan_stylegan_cat
python3 evaluation/clean_fid/evaluate.py --model huggan_stylegan_cat
```

The archived A100 run generated one image for each seed from 42 to 141 and compared the outputs with 300 manually screened photographs of domestic cats on iNaturalist. Clean-FID was **186.21614811881005** and polynomial KID was **0.04227662791982327**. [Protocol and photographer credits](../../../evaluation/clean_fid/README.md)

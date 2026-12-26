# HugGAN StyleGAN Cat on MLU590

HugGAN StyleGAN Cat is a GenForce StyleGAN checkpoint that generates 256×256 cat images from seeded noise. Both platforms use FP32, truncation 0.7 through the first eight layers, and fixed synthesis noise. [Checkpoint](https://huggingface.co/huggan/stylegan_cat256/tree/65dc0c478431e511ffd6e53841af116d4a3c1f87)

```bash
bash tianyi/platforms/MLU_590/huggan_stylegan_cat/run.sh --seed 42 --count 1 --output-dir /outputs/huggan_stylegan_cat
```

```bash
python3 evaluation/clean_fid/evaluate_MLU590.py --model huggan_stylegan_cat
```

Clean-FID and KID compare 100 generated images with 300 [iNaturalist cat photos](../../../../evaluation/clean_fid/inaturalist_cats.csv). [Dataset and scoring](../../../../evaluation/clean_fid/README.md)

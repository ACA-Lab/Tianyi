# StyleGAN Cat 256 on Ascend 910B

Generate a 256 × 256 image with the [HugGAN checkpoint](https://huggingface.co/huggan/stylegan_cat256).

```bash
bash tianyi/platforms/Ascend_910B/huggan_stylegan_cat/run.sh --seed 42 --output-dir /outputs/huggan_stylegan_cat
```

Measure FID and KID on 100 generated images against 300 [iNaturalist cat photos](../../../../evaluation/clean_fid/inaturalist_cats.csv).

```bash
python3 -m evaluation.clean_fid.evaluate_ascend910b --model huggan_stylegan_cat
```

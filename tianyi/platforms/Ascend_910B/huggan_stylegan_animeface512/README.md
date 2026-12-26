# StyleGAN AnimeFace 512 on Ascend 910B

Generate a 512 × 512 image with the [HugGAN checkpoint](https://huggingface.co/huggan/stylegan_animeface512).

```bash
bash tianyi/platforms/Ascend_910B/huggan_stylegan_animeface512/run.sh --seed 42 --output-dir /outputs/huggan_stylegan_animeface512
```

Measure FID and KID on 100 generated images against 100 [AniGAN test images](../../../../evaluation/anigan_test/).

```bash
python3 -m evaluation.clean_fid.evaluate_ascend910b --model huggan_stylegan_animeface512
```

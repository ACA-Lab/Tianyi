# FBAnimeGAN on Ascend 910B

The runner downloads the [mapping and synthesis graphs](https://huggingface.co/skytnt/fbanime-gan) and generates a 512 × 1024 image.

```bash
bash tianyi/platforms/Ascend_910B/fbanime_gan/run.sh --output-dir /outputs/anime
```

Compare 100 generated images with 99 [CC anime illustrations](https://github.com/alexisVallet/cc-anime-images) using FID and KID.

```bash
python3 -m evaluation.cc_anime_images.evaluate_ascend910b
```

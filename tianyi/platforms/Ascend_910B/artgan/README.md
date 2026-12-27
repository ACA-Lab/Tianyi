# ArtGAN on Ascend 910B

Generate a 64 × 64 painting with [ArtGAN](https://huggingface.co/huggan/ArtGAN).

```bash
bash tianyi/platforms/Ascend_910B/artgan/run.sh --seed 42 --output-dir /outputs/paintings
```

The evaluation compares 10,000 generated images with 2,911 paintings from the [National Gallery of Art](https://github.com/NationalGalleryOfArt/opendata/tree/de7012082a4650f7351bfef70f62c1a98a901741). FID and KID run on CPU.

```bash
python3 -m evaluation.nga_artgan.evaluate_ascend910b
```

# ArtGAN

Generate a 64×64 painting on one A100 using the [HugGAN checkpoint](https://huggingface.co/huggan/ArtGAN/tree/6fdbe9b277300fee0b593cdfb1f68a7b8ca6d627).

```bash
tianyi/models/artgan/run.sh --seed 42 --output-dir /outputs/artgan
python3 -m evaluation.nga_artgan.evaluate
```

The evaluation compares 10,000 generated images with 2,911 primary Open Access paintings from the [National Gallery of Art](https://github.com/NationalGalleryOfArt/opendata/tree/de7012082a4650f7351bfef70f62c1a98a901741). The frozen subset filters for painting records, excludes identifiable WikiArt training matches, and removes exact duplicates after RGB Lanczos resizing to 64×64. KID uses 100 subsets of 1,000 images. The archived result was **KID 0.175661 ± 0.003058** and **FID 205.798913**. These scores describe distance between collections; the checkpoint has no training-image manifest to establish a held-out split.

# ArtGAN on NGA Open Access

The evaluation compares 10,000 native 64 × 64 RGB generations with 2,911 paintings from the National Gallery of Art. The scorer fetches the pinned painting images, resizes them to 64 × 64 with Lanczos, and extracts Inception pool3 features. It reports FID and KID using 100 subsets of 1,000 images. [NGA Open Access data](https://github.com/NationalGalleryOfArt/opendata/tree/de7012082a4650f7351bfef70f62c1a98a901741) · [Frozen references](references.jsonl)

```sh
python3 -m evaluation.nga_artgan.evaluate
```

On MetaX C500, build the shared image and set `MUXI_RENDER_DEVICE` to the allocated render node. The C500 evaluator uses the same seed sequence, batch size and scoring code.

```sh
python3 -m evaluation.nga_artgan.evaluate_MUXIC500
```

The C500 command writes images and `metrics.json` to `outputs/artgan/nga_muxic500/` by default. [C500 inference](../../tianyi/platforms/MUXI_C500/artgan/README.md)

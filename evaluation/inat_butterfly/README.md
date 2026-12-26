# iNaturalist butterfly distribution

```bash
python3 -m evaluation.butterfly.evaluate --model volodymyr_butterfly_ddpm
```

On C500, build the shared image and set `MUXI_RENDER_DEVICE` to the allocated render node. [C500 image](../../dockerfiles/Dockerfile_MUXIC500)

```sh
python3 -m evaluation.inat_butterfly.evaluate_MUXIC500
```

Each platform generates 100 images in batches of four, using seeds 42–141. The reference set contains 100 CC0 [iNaturalist](https://www.inaturalist.org/) photographs from distinct Papilionoidea species, from research-grade observations created in 2024 or later. The [reference manifest](references.json) pins the chosen observations and photo bytes. Each reference is fit with Lanczos resampling inside a white 64 × 64 canvas, using the Pillow 13 resampling order from the archive.

The archived score was **KID 0.178017733 ± 0.005821019** and **FID 271.440868996**. Both platforms score on CPU with ImageNet Inception-v3 pool features and batches of 16. KID uses 100 seeded 50-image subsets and reports the mean and sample standard deviation. The scores describe the distance between generated images and an external butterfly photo set.

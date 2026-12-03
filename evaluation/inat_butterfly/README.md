# iNaturalist butterfly distribution

```bash
python3 evaluation/butterfly/evaluate.py --model volodymyr_butterfly_ddpm
```

One A100 generates 100 images in batches of four, using seeds 42–141. The reference set contains 100 CC0 [iNaturalist](https://www.inaturalist.org/) photographs from distinct Papilionoidea species, from research-grade observations created in 2024 or later. The [reference manifest](references.json) pins the chosen observations and photo bytes. Each reference is fit with Lanczos resampling inside a white 64 × 64 canvas, using the Pillow 13 resampling order from the archive.

The archived score was **KID 0.178017733 ± 0.005821019** and **FID 271.440868996**. Both use ImageNet Inception-v3 pool features. KID uses 100 seeded 50-image subsets and reports the mean and sample standard deviation. The scores describe the distance between generated images and an external butterfly photo set.

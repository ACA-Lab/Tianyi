# CC Anime Images

```bash
GPU_ID=0,1,2 bash evaluation/cc_anime_images/run.sh
```

The A100 run generates 100 images with seeds 42–141 across three GPUs and scores
them on one GPU against the 99 pinned illustrations. KID uses 100 subsets of 50
images. The report includes FID from the same Inception pool3 features.

This cross-source comparison uses illustrations with varied crops and backgrounds.
The reference set has per-image Creative Commons terms and possible overlap with
Danbooru-derived training data. [Reference set and terms](https://github.com/alexisVallet/cc-anime-images/tree/2c0fb017facb338da8dd79372c969fd3f3336738)

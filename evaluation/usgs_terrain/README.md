# USGS 3DEP terrain evaluation

Five public-domain USGS elevation tiles supply 100 disjoint 8 × 8 km
windows. Each window is reprojected at 10 m/pixel, linearly mapped to
grayscale using its tile's elevation range, and resized to 256 × 256.
References are compared with 100 unconditional Terra-4M samples (seeds
42–141). The imagery comes from a different source than the model's SRTM
training data, with possible overlap in geographic coverage.
[USGS 3DEP data catalog](https://data.usgs.gov/datacatalog/data/USGS%3A35f9c4d4-b113-4c8d-8691-47c428c29a5b)

The archived Clean-FID KID was **0.221811982691288** over 100 subsets of
50 images, with FID **332.41434854041484**. These are exploratory
distribution scores on grayscale terrain. An independent run with the
same seeds yielded KID 0.219430605918169.

```sh
python3 evaluation/usgs_terrain/evaluate.py
```

Use `--score-only` to score heightmaps already in the output directory.

## MetaX C500

Build the shared image and select a card as described in the
[Terra-4M guide](../../tianyi/platforms/MUXI_C500/terra_4m/README.md).
Run from the repository root to generate 100 heightmaps in 200 steps each
with seeds 42–141. The evaluator downloads the five USGS GeoTIFFs listed in
[tiles.json](tiles.json) and the Clean-FID Inception weights.

```sh
python3 -m evaluation.usgs_terrain.evaluate_MUXIC500
```

The C500 run extracts features on CPU. Both archived runs used batches of
eight images and two workers. The current A100 script defaults to 16 images
per batch. With 100 subsets of 50 images and subset seed 20261109, KID was
**0.216603** on C500 and **0.221812** on A100, a relative difference of 2.35%.

Results go to `outputs/terra_4m/usgs_muxic500/metrics.json`. Use
`--score-only` to reuse the generated heightmaps.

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

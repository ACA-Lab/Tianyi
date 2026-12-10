# GigaTIME

GigaTIME predicts 23 virtual mIF marker maps from an RGB H&E patch using the author's UNet++ on one A100. The runner writes thresholded marker maps as a channel-first NumPy array. [Author code](https://github.com/prov-gigatime/GigaTIME/tree/acc49b2567fd15ce95b5a82caaab5f0a295b88f7) · [Checkpoint](config.json)

Example input · [synthetic-he-patch.png](synthetic-he-patch.png)

The bundled patch is a synthetic H&E-style image for trying the inference command.

```bash
bash tianyi/models/gigatime/run.sh --image /workspace/tianyi/models/gigatime/synthetic-he-patch.png --output-dir /outputs/masks
python3 evaluation/gigatime/evaluate.py
```

The evaluation downloads the author's 50 released test pairs. It measures Pearson correlation between predicted and target positive-pixel counts in nonoverlapping 8 × 8 blocks. The archived mean was **0.432812416834887** across **663 of 1,050** non-background image-marker pairs. Constant count vectors have undefined correlation. The test subset supports an exploratory comparison of marker maps. [Author test data and usage](https://github.com/prov-gigatime/GigaTIME/tree/acc49b2567fd15ce95b5a82caaab5f0a295b88f7#sample-test-data)

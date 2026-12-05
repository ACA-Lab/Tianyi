# Serega image distribution

```bash
python -m evaluation.serega_distribution.evaluate
```

The evaluation generates 100 images with seeds 42–141. It downloads the original Wikimedia Commons photos, applies the [recorded crops](references.json), and scores the generated images against 13 reference portraits with CPU Clean-FID 0.1.35. Pass `--score-only` to score an existing complete `generated/` folder. The model's `--checkpoint` option also works with the evaluator. If Commons rate-limits a download, rerun with the same output directory to reuse the verified crops, or copy the archive's `reference_images/` contents into the output's `references/` folder.

The archived run measured FID **383.5381904** and KID **0.2219939873**. These are exploratory comparisons with a convenience sample of 13 portraits. The real-feature covariance is rank-deficient, and KID reuses the same 13 reference images in every subset. The values are unsuitable for model ranking.

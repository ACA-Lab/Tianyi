# Serega image distribution

```bash
python -m evaluation.serega_distribution.evaluate
```

The evaluation generates 100 images with seeds 42–141. It downloads the original Wikimedia Commons photos, applies the [recorded crops](references.json), and scores the generated images against 13 reference portraits with CPU Clean-FID 0.1.35. Pass `--score-only` to score an existing complete `generated/` folder. The model's `--checkpoint` option also works with the evaluator. If Commons rate-limits a download, rerun with the same output directory to reuse the verified crops, or copy the archive's `reference_images/` contents into the output's `references/` folder.

The archived run measured FID **383.5381904** and KID **0.2219939873**. These are exploratory comparisons with a convenience sample of 13 portraits. The real-feature covariance is rank-deficient, and KID reuses the same 13 reference images in every subset. The values are unsuitable for model ranking.

## MetaX C500

Set `MUXI_RENDER_DEVICE` and follow the
[C500 model instructions](../../tianyi/platforms/MUXI_C500/serega_image_1_mini/)
for checkpoint access. To use a local checkpoint for the evaluation, put it
in the chosen output directory and pass `--checkpoint /outputs/serega-image-1-mini.pt`.

```bash
python3 -m evaluation.serega_distribution.evaluate_MUXIC500
```

The C500 replay measured FID **383.51378** and KID **0.22196816** with
the same seeds and CPU Clean-FID protocol. Results are written to
`outputs/serega_distribution/muxic500/metrics.json`.

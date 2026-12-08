# Inception Score for ScoreSDE VE Shapes3D

The evaluation generates 100 unconditional 64 × 64 images with seeds 59500–59599
and 1,000 denoising steps. It preserves the two 50-image groups and uses batches
of four within each group. The scorer uses torchvision's ImageNet Inception-v3
weights and reports the mean and sample standard deviation across ten splits.

```sh
python3 -m evaluation.inception_score.evaluate
python3 -m evaluation.inception_score.evaluate_MUXIC500
```

For C500, build the shared image and set `MUXI_RENDER_DEVICE` before running
evaluation. The C500 evaluator runs the scorer on CPU. Shapes3D reference
images are unnecessary for this metric.

The shared CPU scorer reports **2.52979 ± 0.29741** for the 100 C500 outputs
and **2.52834 ± 0.29713** for the 100 archived A100 outputs.

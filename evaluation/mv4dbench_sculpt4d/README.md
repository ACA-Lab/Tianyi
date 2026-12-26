# Sculpt4D on MV4DBench

```bash
python3 evaluation/mv4dbench_sculpt4d/evaluate.py
```

The evaluation uses five named [MV4DBench](https://huggingface.co/datasets/SnoopyFan/MV4DBench)
assets and eight frames per asset from the azimuth-zero views. The archived
one-A100 run used BF16, 12 denoising steps and seeds 42–46. The
[fixture](fixtures.json) identifies the input frames, ground-truth rows, and
original asset authors.

The scorer samples 10,000 points on each predicted and reference surface,
applies the inverse training-coordinate rotation to each prediction, and reports
the mean symmetric Chamfer-L1 over 40 frames. The archival mean is
**0.1648962097050044**. This is a five-asset proxy with unknown training overlap.
Use `--score-only` to score meshes already generated into the output directory.

## MetaX C500

Build the [shared image and select a card](../../tianyi/platforms/MUXI_C500/sculpt4d/README.md).
Both platforms use the same input preparation and CPU scorer. The first sequence
(`avacado`) uses the largest channel distance from the white background for its
alpha mask. The other four use the smallest, matching the reference inputs.

~~~sh
python3 -m evaluation.mv4dbench_sculpt4d.evaluate_MUXIC500
~~~

The command downloads the five views and reference surfaces, generates the
meshes and writes `outputs/sculpt4d-muxic500/mv4dbench/metrics.json`. The C500
mean was **0.1642176570**. Use `--score-only` to rescore the saved meshes.

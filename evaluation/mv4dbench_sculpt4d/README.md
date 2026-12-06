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

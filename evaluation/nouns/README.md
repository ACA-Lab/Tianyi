# Cross-collection FID and KID on CC0 Nouns

[Dataset selection and metric rationale](../README.md#distribution-comparisons-with-clean-fid)

You can generate the frozen outputs and score them in separate invocations.

```sh
python3 evaluation/nouns/evaluate.py --model huggingnft_alpacadabraz --generate-only
python3 evaluation/nouns/evaluate.py --model huggingnft_alpacadabraz --score-only
```

```sh
python3 evaluation/nouns/evaluate.py --model huggingnft_alpacadabraz
```

This evaluation generates 10,000 unconditional images with seeds 42 through 10,041. The reference consists of every row of the pinned CC0 Nouns training split. Each 320 × 320 reference image is converted to RGB and downsampled to 32 × 32 with nearest-neighbour interpolation; all 49,859 rasters are distinct. The evaluator checks an ordered digest of the decoded reference pixels against the archived sequence. [Reference Parquet](https://huggingface.co/datasets/m1guelpf/nouns/blob/505bb434cc751d0b5158ae82f368a7c63e7a94c6/data/train-00000-of-00001-72206f7d9a3e29b2.parquet)

Each model specifies its feature raster. The 32 × 32 protocol resizes generated images to the reference size. The 256 × 256 protocol resizes both the generated images and the 32 × 32 reference art to 256 × 256 with nearest-neighbour interpolation. Both use the 2,048-dimensional pool3 output of the canonical pytorch-fid InceptionV3 with its internal normalization and resize. Reference features are cached separately by pixel sequence and Inception weights in the Torch cache. [Inception implementation and weights](https://github.com/mseitzer/pytorch-fid/tree/v0.3.0)

The report contains FID and the mean and sample standard deviation of unbiased cubic-polynomial KID on 100 pairs of independently sampled 1,000-image subsets (NumPy RandomState seed 42). Lower values indicate closer distributions under the chosen representation. These descriptive scores compare distinct collections, whose training membership overlap has not been audited.

The command writes native PNGs and their seed manifest under `outputs/<model>/nouns/generated/` and saves `metrics.json` in the parent directory.

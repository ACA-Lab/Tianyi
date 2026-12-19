# Bernini-R MLX INT4

```sh
tianyi/models/bernini_r_mlx_int4/run.sh --prompt 'A flock of birds crossing a quiet lake' \
  --seed 42 --output /outputs/lake.mp4
```

The first run downloads the [MLX INT4 checkpoint](https://huggingface.co/mlx-community/Bernini-R-int4/tree/cde3acb70d220f8f4ae29cf844108bddcde0376d)
and converts the group-64 affine expert weights to BF16 for the CUDA renderer.
The converted checkpoint stays in the Torch cache. The archived run used one
A100, 33 frames at 640 × 384 and 16 fps, and 20 denoising steps.

```sh
python3 evaluation/vbench_t2v/evaluate.py --model bernini_r_mlx_int4
```

The archived 15-prompt VBench proxy averaged **0.7014713874** across 16 dimensions.
[Evaluation](../../../evaluation/vbench_t2v/README.md)

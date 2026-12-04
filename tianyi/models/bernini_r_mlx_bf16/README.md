# Bernini-R MLX BF16

```sh
tianyi/models/bernini_r_mlx_bf16/run.sh --prompt 'A flock of birds crossing a quiet lake' \
  --seed 42 --output /outputs/lake.mp4
```

The first run downloads the [MLX checkpoint](https://huggingface.co/mlx-community/Bernini-R-bf16) and converts the experts, UMT5 encoder and Wan VAE to the CUDA renderer's layout. It stores the converted checkpoint in the Torch cache. Inference uses one A100 and generates 33 frames at 640 × 384 and 16 fps.

```sh
python3 evaluation/vbench_t2v/evaluate.py --model bernini_r_mlx_bf16
```

The archived 15-prompt VBench proxy averaged **0.7015961011** across 16 dimensions. [Evaluation](../../../evaluation/vbench_t2v/README.md)

# Bernini-R MLX INT4 on MLU590

[Bernini-R](https://huggingface.co/mlx-community/Bernini-R-int4) generates a video from a text prompt. The two denoisers are stored as 4-bit MLX weights. The first run reconstructs them in BF16 using the scale and bias for each group of 64 values.

## Inference

```sh
bash tianyi/platforms/MLU_590/bernini_r_mlx_int4/run.sh \
  --prompt 'A flock of birds crossing a quiet lake' --seed 42 --output /outputs/lake.mp4
```

The launcher fetches the checkpoint, [model configuration and tokenizer](https://huggingface.co/ByteDance/Bernini-R-Diffusers) from Hugging Face. It caches the converted weights under the Torch cache directory. The [shared settings](../../../models/bernini_r_mlx_int4/config.json) use 20 UniPC steps and flow shift 3 to produce 33 frames at 640 × 384 and 16 fps.

## Evaluation

```sh
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model bernini_r_mlx_int4
```

The runner generates 15 clips on one MLU590 with seeds 42–56. VBench scores the clips on CPU and reports the mean of 16 dimensions.

# Bernini-R MLX BF16 on MLU590

[Bernini-R](https://huggingface.co/mlx-community/Bernini-R-bf16) generates video from a text prompt. Its high-noise and low-noise transformers run in turn on one MLU590. Both use BF16, with the patch bias added after the convolution rounds to BF16.

## Inference

```sh
bash tianyi/platforms/MLU_590/bernini_r_mlx_bf16/run.sh \
  --prompt 'A flock of birds crossing a quiet lake' --seed 42 --output /outputs/lake.mp4
```

The first run downloads the MLX weights and [Wan configuration and tokenizer](https://huggingface.co/Wan-AI/Wan2.2-T2V-A14B-Diffusers) from Hugging Face. The converted weights stay in the Torch cache. Allow about 140 GB for the two copies.

## Evaluation

```sh
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model bernini_r_mlx_bf16
```

Inference and evaluation use the [A100 settings](../../../models/bernini_r_mlx_bf16/config.json) of 33 frames at 640 × 384 and 16 fps, 20 UniPC steps and flow shift 5. The evaluator generates 15 clips with seeds 42–56 and runs the 16 VBench metrics on CPU. The MLU590 run averaged **0.713582**.

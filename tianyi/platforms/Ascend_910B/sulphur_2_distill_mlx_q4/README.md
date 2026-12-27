# Sulphur 2 Distilled MLX Q4 on Ascend 910B

The first run converts the [MLX Q4 transformer and connector](https://huggingface.co/MLXBits/sulphur-2-distill-mlx-q4) to BF16. The converted files take 44.3 GB in the Hugging Face cache.

Generate 49 frames at 1024 × 576 and 24 fps.

```bash
bash tianyi/platforms/Ascend_910B/sulphur_2_distill_mlx_q4/run.sh \
  --prompt 'A boat crossing a quiet lake at sunrise' --seed 42 --output /outputs/sulphur_2_distill_mlx_q4.mp4
```

Score 15 [VBench prompts](../../../../evaluation/vbench_t2v/) across 16 dimensions.

```bash
python3 -m evaluation.vbench_t2v.evaluate_ascend910b --model sulphur_2_distill_mlx_q4
```

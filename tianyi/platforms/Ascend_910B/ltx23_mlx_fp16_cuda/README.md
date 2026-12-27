# LTX-2.3 MLX FP16 on Ascend 910B

Packing the [MLX FP16 weights](https://huggingface.co/gajesh/LTX-2.3-mlx-fp16) preserves the original tensor values. Allow about 140 GB across the Hugging Face and Torch caches.

Generate 49 frames at 1024 × 576 and 24 fps.

```bash
bash tianyi/platforms/Ascend_910B/ltx23_mlx_fp16_cuda/run.sh \
  --prompt 'A boat crossing a quiet lake at sunrise' --seed 42 --output /outputs/ltx23_mlx_fp16_cuda.mp4
```

Score 15 [VBench prompts](../../../../evaluation/vbench_t2v/) across 16 dimensions.

```bash
python3 -m evaluation.vbench_t2v.evaluate_ascend910b --model ltx23_mlx_fp16_cuda
```

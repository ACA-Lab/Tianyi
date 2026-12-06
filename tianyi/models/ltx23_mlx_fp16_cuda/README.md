# LTX-2.3 MLX FP16 on CUDA

The CUDA 12.4 launcher downloads [the MLX FP16 checkpoint](https://huggingface.co/gajesh/LTX-2.3-mlx-fp16/tree/b58b3365a071cde418b8428b64eef442152767ff) and packs its tensors and tokenizer into ComfyUI checkpoints. It keeps the FP16 tensor values. ComfyUI uses BF16 transformer compute on A100. The source and converted checkpoints together take about 140 GB in the Hugging Face and Torch caches.

```bash
GPU_ID=0 tianyi/models/ltx23_mlx_fp16_cuda/run.sh \
    --prompt "A boat crossing a quiet lake at sunrise" \
    --seed 42 --output outputs/ltx23_mlx_fp16.mp4
```

```bash
GPU_ID=0 python -m evaluation.vbench_t2v.evaluate --model ltx23_mlx_fp16_cuda
```

The archived evaluation used 15 VBench prompts, seeds 42–56, and 49 frames at 1024 × 576 and 24 fps. The equal-weight mean across 16 dimensions was 0.700134. The subset has one or two clips per dimension. Visual review found poor prompt alignment on positions 6, 7, 8, 10, 11, 12, 13 and 14.

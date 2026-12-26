# Sulphur 2 Distill MLX Q4 on MLU590

[Sulphur 2 Distill](https://huggingface.co/MLXBits/sulphur-2-distill-mlx-q4)
generates 49 frames at 24 fps from a text prompt. The first stage samples at
512 × 288. The spatial upscaler doubles the resolution and LCM refines the
result at 1024 × 576.

## Inference

The first run downloads the [pinned weights](../../../models/sulphur_2_distill_mlx_q4/config.json)
and converts the MLX Q4 tensors to BF16. Allow about 43 GB in the Hugging Face
cache for the two converted files, in addition to the downloads.

Both samplers start from the same seed. They use the shared
`$HF_HOME/tianyi/a100-sincos` tables. On a new installation, run
`python3 -m scripts.build_mlu590_sincos` once on an A100 with CUDA 12.4
and copy that directory to the MLU host.

```bash
bash tianyi/platforms/MLU_590/sulphur_2_distill_mlx_q4/run.sh --prompt 'a person swimming in ocean' \
    --seed 42 --output /outputs/swimmer.mp4
```

## Evaluation

```bash
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model sulphur_2_distill_mlx_q4
```

The short-clip [VBench](../../../../evaluation/vbench_t2v) evaluation uses one
clip per prompt for 15 prompts, with seeds 42–56. The CPU scorer checks all
49 frames decode and reports the mean of 16 dimensions.

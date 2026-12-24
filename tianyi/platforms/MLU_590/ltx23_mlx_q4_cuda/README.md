# LTX-2.3 Distilled INT4 on MLU590

The [MLX Q4 listing](https://huggingface.co/gajesh/LTX-2.3-mlx-q4) corresponds
to the [distilled 1.1 INT4 checkpoint](https://huggingface.co/Hippotes/LTX-2.3-quants)
used for the A100 run. Both platforms load the same checkpoint and Gemma text
encoder. The [workflow](../../../models/ltx23_mlx_q4_cuda/workflow.json) produces
121 frames at 960 × 544 and 24 fps with eight Euler ancestral CFG++ steps.

## Inference

The first run downloads the [pinned weights](../../../models/ltx23_mlx_q4_cuda/config.json).
The sampler reads the shared sine and cosine tables in `$HF_HOME/tianyi/a100-sincos`.
For a new cache, run `python3 -m scripts.build_mlu590_sincos` once on an A100
with CUDA 12.4 and copy that directory to the MLU host.

```bash
bash tianyi/platforms/MLU_590/ltx23_mlx_q4_cuda/run.sh \
    --prompt 'a person swimming in ocean' --seed 42 --output /outputs/ltx_int4.mp4
```

## Evaluation

```bash
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model ltx23_mlx_q4_cuda
```

[VBench](../../../../evaluation/vbench_t2v) uses 15 prompts and seeds 42–56.
The CPU scorer checks that all 121 frames decode and reports the mean of
16 dimensions on the video stream.

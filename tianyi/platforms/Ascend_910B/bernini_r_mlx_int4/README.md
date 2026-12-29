# Bernini-R MLX INT4 on Ascend 910B

The first run downloads the [INT4 weights](https://huggingface.co/mlx-community/Bernini-R-int4) and [base configuration](https://huggingface.co/ByteDance/Bernini-R-Diffusers). Allow 65 GiB in the Torch cache for the converted checkpoint. The [20-step sampler](../../../models/bernini_r_mlx_int4/config.json) generates 33 frames at 640 × 384 and 16 fps.

```bash
bash tianyi/platforms/Ascend_910B/bernini_r_mlx_int4/run.sh --prompt 'A flock of birds crossing a quiet lake' --seed 42 --output /outputs/lake.mp4
```

The mean over 16 [VBench](../../../../evaluation/vbench_t2v/) dimensions was **0.674388** on 15 prompts.

```bash
python3 -m evaluation.vbench_t2v.evaluate_ascend910b --model bernini_r_mlx_int4
```

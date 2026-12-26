# Bernini-R MLX INT4 on MetaX C500

Bernini-R generates video from a text prompt using two Wan experts. On first
use, the runner downloads the [MLX INT4 checkpoint](https://huggingface.co/mlx-community/Bernini-R-int4/tree/cde3acb70d220f8f4ae29cf844108bddcde0376d)
and [renderer configuration](https://huggingface.co/ByteDance/Bernini-R-Diffusers/tree/de8c4621d3ac75cc33efe3db8deaed2023e9ac8c).
It uses the A100 converter to unpack each group of 64 quantized weights into
BF16 and caches the result for subsequent runs.

## Inference

Use the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and
set `MUXI_RENDER_DEVICE` to the allocated card. The renderer uses APG guidance
and 20 UniPC steps with flow shift 3. The output contains 33 frames at
640 × 384 and 16 fps.

```sh
bash tianyi/platforms/MUXI_C500/bernini_r_mlx_int4/run.sh \
  --prompt 'A flock of birds crossing a quiet lake' --seed 42 --output /outputs/lake.mp4
```

## Evaluation

Generate one clip per prompt in the [15-prompt VBench subset](../../../../evaluation/vbench_t2v/README.md)
and compute the mean of the 16 dimension scores on CPU.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model bernini_r_mlx_int4
```

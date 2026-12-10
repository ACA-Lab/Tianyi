# SCAIL-Preview

Example input · [scail-example](scail-example/)

```sh
GPU_ID=0,1,2,3,4 tianyi/models/scail_preview/run.sh \
  --prompt 'A person performs a dance' \
  --condition /workspace/tianyi/models/scail_preview/scail-example --output /outputs/dance.mp4
```

The condition directory contains a reference image (`ref.jpg`) and a rendered
pose video (`rendered.mp4`). The first launch downloads the checkpoint from
[zai-org/SCAIL-Preview](https://huggingface.co/zai-org/SCAIL-Preview) and caches
the Wan-format conversion. The sampler shards T5 and the denoiser across five
A100s and uses UniPC with 40 steps, shift 3, and guidance 5.

```sh
GPU_ID=0,1,2,3,4 python3 evaluation/scail_preview_xdance5/evaluate.py
```

The evaluator downloads the five archived
[X-Dance](https://huggingface.co/datasets/MCG-NJU/X-Dance) pairs and uses the
first 65 pose frames, with seeds 42 through 46. The archived ten-dimension
VBench-I2V macro mean was **0.753119**. This proxy uses static camera targets
and measures video quality. Pose adherence requires a separate metric.

# Bernini-R 1.3B on MetaX C500

Bernini-R generates video from text with a BF16 denoiser, Q5_K_M UMT5
encoder and Wan 2.1 VAE. The [A100 workflow](../../../models/bernini_r_1_3b/workflow.json)
uses the native guider and 30 Euler steps on the simple schedule. Each
clip has 33 frames at 832 × 480 and plays at 16 fps.

## Generate a clip

Use the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500)
and set `MUXI_RENDER_DEVICE` to the allocated card's render node.
The launcher downloads the [weights](https://huggingface.co/neuregex/Bernini-1.3B-ComfyUI/tree/a34c3f96f60566e47b8729712ac92a29f87955b1)
on first use.

```sh
bash tianyi/platforms/MUXI_C500/bernini_r_1_3b/run.sh \
  --prompt 'a person swimming in ocean' --seed 42 --output /outputs/bernini.mp4
```

## Evaluate on VBench

[VBench T2V](../../../../evaluation/vbench_t2v/README.md) generates one clip
per prompt with seeds 42–56 and averages the 16 dimension scores on CPU.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model bernini_r_1_3b
```

With both sets of WebP outputs encoded using FFmpeg 7.0.2, the mean
VBench scores were 0.689206 on A100 and 0.687809 on C500.

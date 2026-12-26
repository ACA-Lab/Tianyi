# LongCat-Video on MetaX C500

[LongCat-Video](https://huggingface.co/meituan-longcat/LongCat-Video)
generates a six-second video from a text prompt. It uses the
[A100 settings](../../../models/longcat_video/config.json) for BF16 weights,
50 flow-matching steps, CFG 4 and 93 frames at 832 × 480 and 15 fps.
One C500 processes the two width slices in the same order as the two
A100 ranks. The text encoder moves to CPU after prompt encoding.

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500)
and set `MUXI_RENDER_DEVICE` to the allocated render node. Run from the
repository root. The launcher downloads the checkpoint from Hugging Face
and saves the video in `outputs/longcat_video.mp4`.

```sh
bash tianyi/platforms/MUXI_C500/longcat_video/run.sh \
  --prompt 'a person swimming in ocean' --seed 42
```

## Evaluation

[VBench T2V](../../../../evaluation/vbench_t2v/README.md) generates one
video for each of 15 prompts with seeds 42–56. The CPU evaluator checks
the decoded frame counts and averages the 16 dimension scores.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model longcat_video
```

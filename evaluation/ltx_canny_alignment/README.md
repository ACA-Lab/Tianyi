# LTX-2.3 Canny alignment

```sh
python3 -m evaluation.ltx_canny_alignment.evaluate
```

The evaluation builds Canny guides from the first 89 frames of the Lightricks walking clip, then generates and scores one video. Pass `--prediction` to score an existing MP4. [Pinned source clip](https://github.com/Lightricks/ComfyUI-LTXVideo/blob/ba2626426fb6b4255c92706c01ce31f5e795619d/example_workflows/ic_lora/man_walking.mp4)

Archived run M001996 scored **0.7217096740** edge F1. Matching uses a two-pixel square tolerance and pools edge counts across frames. The proxy measures guide alignment on this clip. The generated person retained modern clothing.

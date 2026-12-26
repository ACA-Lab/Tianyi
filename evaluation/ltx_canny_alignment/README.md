# LTX-2.3 Canny alignment

```sh
python3 -m evaluation.ltx_canny_alignment.evaluate
```

The evaluation builds Canny guides from the first 89 frames of the Lightricks walking clip, then generates and scores one video. Pass `--prediction` to score an existing MP4. [Pinned source clip](https://github.com/Lightricks/ComfyUI-LTXVideo/blob/ba2626426fb6b4255c92706c01ce31f5e795619d/example_workflows/ic_lora/man_walking.mp4)

Archived run M001996 scored **0.7217096740** edge F1. Matching uses a two-pixel square tolerance and pools edge counts across frames. The proxy measures guide alignment on this clip. The generated person retained modern clothing.

## MetaX C500

Follow the [C500 setup](../../tianyi/platforms/MUXI_C500/ltx23_chinese_drama_canny/README.md)
and run from the repository root. The evaluator prepares the same 89 guides,
generates one clip at seed 42 and pools the edge counts across all frames
on the CPU. It writes `generated.mp4` and `metrics.json` under
`outputs/ltx_canny_alignment/muxic500/`.

```sh
python3 -m evaluation.ltx_canny_alignment.evaluate_MUXIC500
```

To score a clip generated with the same guides, add `--prediction path/to/clip.mp4`.

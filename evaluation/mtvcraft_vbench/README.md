# MTVCraft VBench

The evaluator extracts the 2.1-second speech segment starting at 6 seconds in the published MP4 and generates a 51-frame clip at 24 fps using seed 188. The 10 VBench 0.1.5 custom-input judges measure video quality on that clip. The archived macro mean was **0.6474667281839016**. [Author video](https://huggingface.co/BAAI/MTVCraft/blob/ba648ae640757dcf86969af61aa95905d18c4bb7/video.mp4)

```bash
GPU_ID=0 python3 evaluation/mtvcraft_vbench/evaluate.py
```

Pass `--score-only --output-dir <directory>` to score an existing `generated.mp4`.

## MetaX C500

Follow the [C500 setup](../../tianyi/platforms/MUXI_C500/mtvcraft/README.md#inference)
to prepare the shared image and sampling table. The evaluator downloads the
same author example, extracts the speech segment with FFmpeg and generates
one clip with seed 188. CPU scoring writes the ten dimension scores and
their mean to `outputs/mtvcraft/vbench-muxic500/vbench_metrics.json`.

```sh
python3 -m evaluation.mtvcraft_vbench.evaluate_MUXIC500
```

Use `--score-only --output-dir <directory>` to score an existing
`generated.mp4`. The 0.641945 mean covers the video frames only. Audio quality,
lip sync and speaker identity are outside this evaluation.

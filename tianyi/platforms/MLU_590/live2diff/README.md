# Live2Diff on MLU590

[Live2Diff](https://github.com/open-mmlab/Live2Diff) uses depth and motion
to restyle a video one frame at a time. It warms up on eight frames and
uses steps 25, 31, 37 and 43 of the 50-step schedule. The MLU port uses
Cambricon's xFormers and the full SD 1.5 VAE.

## Inference

Place a short video in `outputs/`. The first run downloads
[Live2Diff](https://huggingface.co/Leoxing/Live2Diff), SD 1.5, MiDaS and
the LCM LoRA. The [shared image](../../../../dockerfiles/README.md#mlu590-images)
writes the translated GIF and its processed input to `outputs/`.

```bash
bash tianyi/platforms/MLU_590/live2diff/run.sh \
    --video /outputs/input.mp4 --prompt 'watercolor illustration of a car driving along a mountain road' \
    --seed 42 --output /outputs/watercolor.gif
```

## Evaluation

```bash
python3 evaluation/live2diff_edge/evaluate_MLU590.py --model live2diff
```

The [evaluator](../../../../evaluation/live2diff_edge/README.md) downloads
the 49-frame car clip and compares 44 translated frames with their matching
input frames. The mean edge F1 measures how much of the scene geometry
survives the style change, with a one-pixel tolerance.

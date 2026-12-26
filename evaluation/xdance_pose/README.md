# X-Dance pose diagnostic

This single-clip check measures how closely Wan2.2 Animate follows the
motion of a driving video. It covers one low-resolution example from
[X-Dance](https://huggingface.co/datasets/MCG-NJU/X-Dance/tree/da23eb05841d22367d69505bc8deb42a9e9f181f).

The evaluator downloads the reference image and driving video, takes the
first 62 frames and extracts motion at 30 fps. It uses a 640 × 360 target
area and adds eight rows above and below the portrait frame. Both launchers
generate 77 frames at 352 × 640 with seed 50 and 20 UniPC steps.

## A100

Build the [A100 image](../../tianyi/models/wan22_animate/README.md) and run
from the repository root with four cards.

```bash
GPU_ID=0,1,2,3 python3 -m evaluation.xdance_pose.evaluate
```

## MUXI_C500

Build the [C500 image](../../tianyi/platforms/MUXI_C500/wan22_animate/README.md)
and set `MUXI_RENDER_DEVICE` to one assigned render node.

```bash
python3 -m evaluation.xdance_pose.evaluate_MUXIC500
```

## Scores

The CPU scorer removes the padding and compares driver frames 0, 20, 41
and 61 with generated frames 0, 25, 51 and 76. It centers each pose and
normalizes distances by the diagonal of the visible joints' bounding box.
PCK reports the fraction of joint pairs within each distance threshold.

The video and `metrics.json` are saved under `outputs/xdance_pose/`.
The recorded runs matched 80 joints across the four frame pairs.

| Platform | PCK@0.1 | PCK@0.2 | Mean normalized pose error |
| --- | ---: | ---: | ---: |
| A100 | 1.0000 | 1.0000 | 0.016696 |
| MUXI_C500 | 1.0000 | 1.0000 | 0.017373 |

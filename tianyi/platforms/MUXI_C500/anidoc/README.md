# AniDoc on MetaX C500

[AniDoc](https://github.com/yihao-meng/AniDoc) uses a reference drawing
to color a sequence of sketches. The C500 entry shares the [A100 weight
loader](../../../models/anidoc/infer.py) and runs point tracking in FP32
and video diffusion in FP16.

## Inference

Build the [shared C500 image](../README.md#setup) and select a card.
Put the drawing and driving clip in the same input directory.
The first run downloads [AniDoc](https://huggingface.co/Yhmeng1106/anidoc)
and its [supporting weights](../../../models/anidoc/checkpoints.json).

```sh
TIANYI_ASSET_DIR=/path/to/inputs bash tianyi/platforms/MUXI_C500/anidoc/run.sh \
  --reference /assets/drawing.png --control /assets/sketch.mp4 \
  --output-dir /outputs/anidoc --seed 42
```

## Evaluation

The [motion benchmark](../../../../evaluation/anidoc_motion/README.md)
compares optical flow in the driving clip and the 14 generated frames.
It uses the author's sample pair, 25 diffusion steps and seed 42.

```sh
bash tianyi/platforms/MUXI_C500/anidoc/run.sh --evaluate --work-dir /outputs/anidoc_motion
```

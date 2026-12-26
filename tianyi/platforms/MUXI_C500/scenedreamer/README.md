# SceneDreamer on MetaX C500

[SceneDreamer](https://github.com/FrozenBurning/SceneDreamer) builds a
landscape from terrain maps and renders it from a moving camera. This
runner downloads the [published generator](https://huggingface.co/FrozenBurning/SceneDreamer)
and renders the first frame with camera 4 at 960 × 540 and 40 ray samples.

## Inference

Build the [shared C500 image](../whitebox_cartoonizer/README.md#inference)
and set `MUXI_RENDER_DEVICE` to the assigned card.

```sh
bash tianyi/platforms/MUXI_C500/scenedreamer/run.sh \
  --seed 42 --output-dir /outputs/scenedreamer/seed42
```

The first frame is `camera_04/rgb_render/00000.png` under the output directory.

## Evaluation

The [KID evaluation](../../../../evaluation/scenedreamer_kid/README.md)
uses the same terrain maps as the A100 run for seeds 42–46. Set
`--terrain-dir` to the directory containing all five seed folders.

```sh
python3 -m evaluation.scenedreamer_kid.evaluate_MUXIC500 \
  --terrain-dir outputs/scenedreamer/commons_kid
```

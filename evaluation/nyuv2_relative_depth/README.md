# NYUv2 median-aligned relative depth

```sh
python3 evaluation/nyuv2_relative_depth/evaluate.py --model da3_base
```

The 100 RGB inputs come from the author's DSINE evaluation ZIP. The loader fetches the selected members by HTTP range. Each frame was matched to its filled depth map in the NYUv2 labeled MAT file by unique nearest RGB similarity. The manifest lists the matched zero-based rows. [DSINE data](https://github.com/baegwangbin/DSINE/tree/ef0c2afa32b4dd19cb8ca4567c652802cd92591c) · [NYU Depth V2](https://cs.nyu.edu/~fergus/datasets/nyu_depth_v2.html) · [Frame manifest](../dsine_nyuv2/frames.jsonl)

Resize the floating-point prediction to 640 × 480 with Pillow bilinear interpolation. Keep rows 45–470 and columns 41–600, with finite reference depths in [0.1, 10] metres. Within each image, multiply the prediction by median(reference) / median(prediction). Score absolute relative error, RMSE and the fraction of pixels within a depth ratio of 1.25. Each frame has equal weight in the final result.

## MetaX C500

Build the shared C500 image and select a render node. The evaluator uses the same 100 RGB frames and filled depth maps as A100. It saves the predictions, per-frame scores, and `metrics.json` under `outputs/da3_base/nyuv2-muxic500/` by default. [C500 setup](../../tianyi/platforms/MUXI_C500/whitebox_cartoonizer/README.md)

```sh
python3 -m evaluation.nyuv2_relative_depth.evaluate_MUXIC500 --model da3_base
```

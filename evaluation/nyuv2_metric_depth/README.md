# NYUv2 metric depth

```sh
python3 evaluation/nyuv2_metric_depth/evaluate.py --model da3_nested_giant_large
```

Read the first 100 entries of the official NYUv2 test split in order. Inference receives one 640 × 480 RGB image at a time and uses seed 42 plus its position. The target is the corresponding unfilled Kinect depth map in metres. [Dataset](https://cs.nyu.edu/~fergus/datasets/nyu_depth_v2.html) · [Test split](https://horatio.cs.nyu.edu/mit/silberman/indoor_seg_sup/splits.mat)

Resize each native prediction to the full target frame with bilinear interpolation and `align_corners=False`. Score finite raw depth values from 0.1 through 10 metres at the predicted metric scale. Record mean absolute relative error (AbsRel), RMSE in metres, and the fraction of pixels within a depth ratio of 1.25. The final scores are arithmetic means across frames. The evaluator saves the native depth arrays, per-frame scores and means.

## MetaX C500

Build the shared C500 image and select a render node. The launcher runs the same evaluator on the official test frames and saves the results under `outputs/da3_nested_giant_large/nyuv2-muxic500/` by default. [C500 setup](../../tianyi/platforms/MUXI_C500/whitebox_cartoonizer/README.md)

```sh
python3 -m evaluation.nyuv2_metric_depth.evaluate_MUXIC500 --model da3_nested_giant_large
```

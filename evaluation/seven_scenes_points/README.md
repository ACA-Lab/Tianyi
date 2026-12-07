# 7-Scenes point maps

The evaluator reads frames 0 and 10 from the selected Chess sequence, runs two-view reconstruction on one A100 and compares the predicted points with the corresponding Kinect depth maps. [Microsoft 7-Scenes](https://www.microsoft.com/en-us/research/project/rgb-d-dataset-7-scenes/)

Depth is resized to 224 × 224 with nearest-neighbor sampling. Backprojection uses the 640 × 480 intrinsics `(585, 585, 320, 240)` scaled to 224 × 224. The recorded two-frame protocol retains finite points, including Kinect zero-depth pixels at the origin. Each prediction is scaled by the ratio of median point distances to the camera. For each frame the metric averages both directions of nearest-neighbor Euclidean distance on every tenth point. The sequence result is the mean of the two frame scores, in meters.

```sh
python3 evaluation/seven_scenes_points/evaluate.py --model slam3r_i2p
```

For MetaX C500, set `MUXI_RENDER_DEVICE` to the allocated render node and run:

```sh
python3 evaluation/seven_scenes_points/evaluate_MUXIC500.py --model slam3r_i2p
python3 evaluation/seven_scenes_points/evaluate_MUXIC500.py --model slam3r_l2w
```

The C500 I2P run uses the Chess test sequence 03. The C500 L2W run reproduces the two-frame check on Chess training sequence 01.

Each sequence has its predicted point and confidence maps under `outputs/<model>/seven_scenes_points/`. The per-frame scales, counts, distances and two-frame means are in `metrics.json`.

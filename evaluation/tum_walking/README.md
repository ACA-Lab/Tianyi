# TUM RGB-D walking_xyz

```sh
python3 evaluation/tum_walking/evaluate.py --model human3r
```

The evaluator takes the first 16 RGB timestamps in Freiburg 3 walking_xyz and pairs each with the nearest motion-capture timestamp. The first three frames share their nearest tracked pose. The maximum time difference is 0.083808 s. [TUM RGB-D sequence](https://cvg.cit.tum.de/data/datasets/rgbd-dataset/download#freiburg3_walking_xyz)

A single similarity transform aligns the predicted camera centers to the tracked trajectory. Absolute trajectory error is the root mean squared distance between the aligned centers. Relative pose error compares consecutive rigid displacements in the aligned trajectory and reports translation in meters and rotation in degrees. Predicted poses, tracked poses and metrics are saved under `outputs/human3r/tum_walking/`.

On MetaX C500, use the shared C500 image and set `MUXI_RENDER_DEVICE` to the
allocated render node.

```sh
python3 -m evaluation.tum_walking.evaluate_MUXIC500 --model human3r
```

The 16-frame absolute trajectory RMSE is 0.00720213 m on C500 and 0.00720288 m
in the A100 reference.

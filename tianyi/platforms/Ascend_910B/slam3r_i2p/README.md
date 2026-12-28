# SLAM3R Image-to-Points on Ascend 910B

[SLAM3R](https://huggingface.co/siyan824/slam3r_i2p) predicts both point maps relative to the first camera. The NPZ also includes per-pixel confidence.

```sh
tianyi/platforms/Ascend_910B/slam3r_i2p/run.sh \
  --first /workspace/tianyi/models/slam3r_i2p/kitchen-00.jpg \
  --second /workspace/tianyi/models/slam3r_i2p/kitchen-08.jpg --output /outputs/points.npz
python3 -m evaluation.seven_scenes_points.evaluate_ascend910b
```

On frames 0 and 10 of [7-Scenes Chess](https://www.microsoft.com/en-us/research/project/rgb-d-dataset-7-scenes/) seq-03, mean scale-aligned Chamfer distance was **0.384836 m** (A100 **0.384912 m**).

# STream3R on Ascend 910B

[STream3R](https://huggingface.co/yslan/STream3R) predicts depth and world points from successive RGB frames in causal mode.

```bash
frames=/workspace/tianyi/models/stream3r
bash tianyi/platforms/Ascend_910B/stream3r/run.sh --images "$frames/kitchen-00.jpg" "$frames/kitchen-08.jpg" --output /outputs/geometry.npz
```

Measure median-aligned depth error on frames 0 and 10 of [7-Scenes Chess](../../../../evaluation/seven_scenes_depth/) sequence 03.

```bash
python3 -m evaluation.seven_scenes_depth.evaluate_ascend910b --model stream3r
```

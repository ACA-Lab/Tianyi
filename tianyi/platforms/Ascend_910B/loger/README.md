# LoGeR on Ascend 910B

[LoGeR](https://huggingface.co/Junyi42/LoGeR) reconstructs camera geometry from successive RGB frames with a 32-frame window and three frames of overlap.

```bash
frames=/workspace/tianyi/models/loger
bash tianyi/platforms/Ascend_910B/loger/run.sh --images "$frames/kitchen-00.jpg" "$frames/kitchen-08.jpg" --output /outputs/geometry.npz
```

Measure median-aligned depth error on frames 0 and 10 of [7-Scenes Chess](../../../../evaluation/seven_scenes_depth/) sequence 03.

```bash
python3 -m evaluation.seven_scenes_depth.evaluate_ascend910b --model loger
```

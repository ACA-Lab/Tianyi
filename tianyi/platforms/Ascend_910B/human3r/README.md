# Human3R on Ascend 910B

[Human3R](https://huggingface.co/faneggg/human3r) estimates camera poses from RGB frames in temporal order. The runner also downloads the [SMPL mean parameters](../../../models/human3r/config.json).

```bash
frames=/workspace/tianyi/models/human3r
bash tianyi/platforms/Ascend_910B/human3r/run.sh --frames "$frames/person-frame-1.jpg" "$frames/person-frame-2.jpg" --output /outputs/poses.npy
```

[Measure trajectory error on the first 16 frames of TUM walking_xyz](../../../../evaluation/tum_walking/).

```bash
python3 -m evaluation.tum_walking.evaluate_ascend910b --model human3r
```

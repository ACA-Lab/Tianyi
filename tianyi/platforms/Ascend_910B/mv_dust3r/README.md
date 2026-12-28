# MV-DUSt3R on Ascend 910B

[MV-DUSt3R](https://huggingface.co/Zhenggang/MV-DUSt3R/) reconstructs eight views in the first camera’s coordinates.

```bash
frames=/workspace/tianyi/models/mv_dust3r
bash tianyi/platforms/Ascend_910B/mv_dust3r/run.sh --images "$frames"/kitchen-view-{00..07}.jpg --output /outputs/points.npz
```

[Measure reference depth AbsRel on eight 7-Scenes Chess views](../../../../evaluation/seven_scenes_reference/).

```bash
python3 -m evaluation.seven_scenes_reference.evaluate_ascend910b --model mv_dust3r
```

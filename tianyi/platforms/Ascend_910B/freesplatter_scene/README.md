# FreeSplatter-S on Ascend 910B

The first run downloads the [scene checkpoint](https://huggingface.co/TencentARC/FreeSplatter). The output contains two camera-to-world matrices and their focal lengths.

```bash
bash tianyi/platforms/Ascend_910B/freesplatter_scene/run.sh \
    --images /workspace/tianyi/models/freesplatter_scene/kitchen-{00,08}.jpg \
    --output /outputs/poses.npz
```

The pose evaluation uses views 0 and 4 from each of the first ten [CO3D](https://huggingface.co/datasets/Caesarrr/co3d_parquet) scenes. AUC@20 was 0.65559 on 910B and 0.64299 on A100.

```bash
python3 -m evaluation.co3d_freesplatter.evaluate_ascend910b --model freesplatter_scene
```

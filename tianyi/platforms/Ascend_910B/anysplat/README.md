# AnySplat on Ascend 910B

The first run downloads the [checkpoint](https://huggingface.co/lhjiang/anysplat/tree/d2e8c343672646041ad4ea518184968f94362f01). The NPZ file contains camera intrinsics and world-to-camera poses in input order.

```bash
tianyi/platforms/Ascend_910B/anysplat/run.sh \
    --images /workspace/tianyi/models/anysplat/kitchen-00.jpg /workspace/tianyi/models/anysplat/kitchen-08.jpg \
    --output /outputs/poses.npz
```

Evaluate AUC@30° on 60 camera pairs from the first ten [CO3D](https://huggingface.co/datasets/Caesarrr/co3d_parquet) scenes.

```bash
python3 -m evaluation.co3d_anysplat.evaluate_ascend910b
```

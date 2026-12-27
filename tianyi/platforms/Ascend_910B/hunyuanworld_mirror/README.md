# HunyuanWorld-Mirror on Ascend 910B

[HunyuanWorld-Mirror](https://huggingface.co/tencent/HunyuanWorld-Mirror) estimates depth, camera poses, intrinsics, points and normals from RGB views. The first run downloads the checkpoint.

```bash
bash tianyi/platforms/Ascend_910B/hunyuanworld_mirror/run.sh \
    --images /workspace/tianyi/models/hunyuanworld_mirror/kitchen-{00,08}.jpg \
    --output /outputs/scene.npz
```

The [ETH3D evaluation](https://huggingface.co/datasets/Uniiii/eth3d_v2) groups three views per scene. Mean scale-aligned AbsRel across 15 views was 0.03756 on 910B and 0.03744 on A100.

```bash
python3 -m evaluation.eth3d_scene_depth.evaluate_ascend910b --model hunyuanworld_mirror
```

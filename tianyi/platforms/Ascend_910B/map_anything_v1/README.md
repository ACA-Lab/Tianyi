# MapAnything v1 on Ascend 910B

The first run downloads [MapAnything v1](https://huggingface.co/facebook/map-anything-v1). Pass two or more views of one scene to save depth maps, camera poses and intrinsics.

```bash
bash tianyi/platforms/Ascend_910B/map_anything_v1/run.sh \
  --images /workspace/tianyi/models/map_anything_v1/kitchen-{00,08}.jpg \
  --output /outputs/scene.npz
```

Evaluate 15 views from five [ETH3D scenes](https://huggingface.co/datasets/Uniiii/eth3d_v2).

```bash
python3 -m evaluation.eth3d_scene_depth.evaluate_ascend910b --model map_anything_v1
```

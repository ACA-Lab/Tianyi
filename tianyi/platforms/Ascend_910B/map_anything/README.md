# MapAnything on Ascend 910B

The first run downloads [MapAnything](https://huggingface.co/facebook/map-anything). Pass two or more views of one scene to save depth maps, camera poses and intrinsics.

```bash
bash tianyi/platforms/Ascend_910B/map_anything/run.sh \
  --images /workspace/tianyi/models/map_anything/kitchen-{00,08}.jpg \
  --output /outputs/scene.npz
```

Evaluate 15 views from five [ETH3D scenes](https://huggingface.co/datasets/Uniiii/eth3d_v2).

```bash
python3 -m evaluation.eth3d_scene_depth.evaluate_ascend910b --model map_anything
```

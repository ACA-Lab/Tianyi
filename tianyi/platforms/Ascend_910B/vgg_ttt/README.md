# VGG-T³ on Ascend 910B

[VGG-T³](https://huggingface.co/nvidia/vgg-ttt) estimates depth, poses and point maps with one test-time update per scene. The first run downloads the full checkpoint.

```bash
tianyi/platforms/Ascend_910B/vgg_ttt/run.sh \
    --images /workspace/tianyi/models/vgg_ttt/kitchen-{00,08}.jpg \
    --output /outputs/scene.npz
```

The [ETH3D evaluation](https://huggingface.co/datasets/Uniiii/eth3d_v2) uses 15 views from five scenes. All three views of each scene share one update. Mean aligned AbsRel was **0.075397**.

```bash
python3 -m evaluation.eth3d_scene_depth.evaluate_ascend910b --model vgg_ttt
```

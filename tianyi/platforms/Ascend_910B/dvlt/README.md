# DVLT on Ascend 910B

DVLT estimates depths, world points and camera parameters from overlapping views. It downloads [DVLT](https://huggingface.co/nvidia/dvlt) and [DINOv2 ViT-B/14 with registers](https://github.com/facebookresearch/dinov2#pretrained-models) on first use.

```bash
tianyi/platforms/Ascend_910B/dvlt/run.sh \
    --images /workspace/tianyi/models/dvlt/kitchen-{00,08}.jpg \
    --output /outputs/scene.npz
```

The [ETH3D evaluation](https://huggingface.co/datasets/Uniiii/eth3d_v2) uses 15 views from five scenes. Reference depths follow the model’s 504-pixel resize and center crop. Mean aligned AbsRel was **0.049918**.

```bash
python3 -m evaluation.eth3d_scene_depth.evaluate_ascend910b --model dvlt
```

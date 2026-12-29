# TRELLIS Normal v0.1 on Ascend 910B

Use a camera-space normal map with a foreground alpha mask. The first run downloads [TRELLIS Normal](https://huggingface.co/Stable-X/trellis-normal-v0-1) and [DINOv2](https://github.com/facebookresearch/dinov2).

```bash
bash tianyi/platforms/Ascend_910B/trellis_normal/run.sh \
    --image /workspace/tianyi/models/trellis_normal/mug-normals.png \
    --output /outputs/mesh.ply
```

The [HY3D-Bench evaluation](../../../../evaluation/hy3d_test_object/) uses view 000, seed 42 and 12 steps per stage. Chamfer-L1 was **0.025487**.

```bash
python3 -m evaluation.hy3d_test_object.evaluate_ascend910b --model trellis_normal
```

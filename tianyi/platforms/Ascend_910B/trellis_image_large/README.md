# TRELLIS Image Large on Ascend 910B

Use an RGBA image with a foreground alpha mask. The first run downloads [TRELLIS Image Large](https://huggingface.co/JeffreyXiang/TRELLIS-image-large) and [DINOv2](https://github.com/facebookresearch/dinov2).

```bash
bash tianyi/platforms/Ascend_910B/trellis_image_large/run.sh \
    --image /workspace/tianyi/models/trellis_image_large/mug.png \
    --output /outputs/mesh.ply
```

The [HY3D-Bench evaluation](../../../../evaluation/hy3d_test_object/) uses view 000, seed 42 and eight steps per stage. Chamfer-L1 was **0.024958**.

```bash
python3 -m evaluation.hy3d_test_object.evaluate_ascend910b --model trellis_image_large
```

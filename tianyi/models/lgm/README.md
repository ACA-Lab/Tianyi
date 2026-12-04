# LGM

Reconstruct a Gaussian PLY from four source images and their camera-to-world matrices. The A100 route uses the fixed-rotation FP16 checkpoint. Camera input follows the IBRNet/OpenCV convention. [Model release](https://huggingface.co/ashawkey/LGM) · [GSO evaluation](../../../evaluation/gso_lgm/)

```sh
bash scripts/run_a100.sh a100-cu124-lgm python -m tianyi.models.lgm.infer \
    --images /outputs/view0.png /outputs/view1.png /outputs/view2.png /outputs/view3.png \
    --poses /outputs/pose0.txt /outputs/pose1.txt /outputs/pose2.txt /outputs/pose3.txt \
    --output /outputs/lgm.ply
```

The rasterizer is licensed for research use. [Gaussian-Splatting License](https://github.com/ashawkey/diff-gaussian-rasterization/blob/8829d14f814fccdaf840b7b0f3021a616583c0a1/LICENSE.md)

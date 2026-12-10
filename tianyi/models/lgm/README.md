# LGM

Reconstruct a Gaussian PLY from four source images and their camera-to-world matrices. The A100 route uses the fixed-rotation FP16 checkpoint. Camera input follows the IBRNet/OpenCV convention. [Model release](https://huggingface.co/ashawkey/LGM) · [GSO evaluation](../../../evaluation/gso_lgm/)

Example inputs · [cube-view-0.png](cube-view-0.png) · [cube-camera-0.txt](cube-camera-0.txt) · [cube-view-1.png](cube-view-1.png) · [cube-camera-1.txt](cube-camera-1.txt) · [cube-view-2.png](cube-view-2.png) · [cube-camera-2.txt](cube-camera-2.txt) · [cube-view-3.png](cube-view-3.png) · [cube-camera-3.txt](cube-camera-3.txt)

The four views and camera matrices describe the same rendered cube.

```sh
bash scripts/run_a100.sh a100-cu124-lgm python -m tianyi.models.lgm.infer \
    --images /workspace/tianyi/models/lgm/cube-view-0.png /workspace/tianyi/models/lgm/cube-view-1.png /workspace/tianyi/models/lgm/cube-view-2.png /workspace/tianyi/models/lgm/cube-view-3.png \
    --poses /workspace/tianyi/models/lgm/cube-camera-0.txt /workspace/tianyi/models/lgm/cube-camera-1.txt /workspace/tianyi/models/lgm/cube-camera-2.txt /workspace/tianyi/models/lgm/cube-camera-3.txt \
    --output /outputs/lgm.ply
```

The rasterizer is licensed for research use. [Gaussian-Splatting License](https://github.com/ashawkey/diff-gaussian-rasterization/blob/8829d14f814fccdaf840b7b0f3021a616583c0a1/LICENSE.md)

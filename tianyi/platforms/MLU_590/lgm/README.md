# LGM on MLU590

LGM reconstructs a Gaussian splat from four RGB images and their camera poses. The runner downloads the [fixed-rotation FP16 checkpoint](https://huggingface.co/ashawkey/LGM/tree/bc0097d24ffc5efc2e6a216edd579128f85f53ab). Each view has a matching 4 × 4 IBRNet camera pose.

Example inputs · [cube-view-0.png](../../../models/lgm/cube-view-0.png) · [cube-camera-0.txt](../../../models/lgm/cube-camera-0.txt) · [cube-view-1.png](../../../models/lgm/cube-view-1.png) · [cube-camera-1.txt](../../../models/lgm/cube-camera-1.txt) · [cube-view-2.png](../../../models/lgm/cube-view-2.png) · [cube-camera-2.txt](../../../models/lgm/cube-camera-2.txt) · [cube-view-3.png](../../../models/lgm/cube-view-3.png) · [cube-camera-3.txt](../../../models/lgm/cube-camera-3.txt)

```sh
bash tianyi/platforms/MLU_590/lgm/run.sh \
  --images /workspace/tianyi/models/lgm/cube-view-0.png \
           /workspace/tianyi/models/lgm/cube-view-1.png \
           /workspace/tianyi/models/lgm/cube-view-2.png \
           /workspace/tianyi/models/lgm/cube-view-3.png \
  --poses /workspace/tianyi/models/lgm/cube-camera-0.txt \
          /workspace/tianyi/models/lgm/cube-camera-1.txt \
          /workspace/tianyi/models/lgm/cube-camera-2.txt \
          /workspace/tianyi/models/lgm/cube-camera-3.txt \
  --output /outputs/scene.ply
```

```sh
python3 evaluation/gso_lgm/evaluate_MLU590.py --model lgm
```

The evaluation downloads the IBRNet Google Scanned Objects renderings and uses the same 30 cases as A100. The network runs in FP16 on MLU590. The held-out camera is rasterized in FP32 on CPU for foreground PSNR. [Dataset and metric](../../../../evaluation/gso_lgm/README.md)

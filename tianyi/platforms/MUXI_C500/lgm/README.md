# LGM on MetaX C500

LGM reconstructs a Gaussian splat from four RGB images and their camera-to-world
matrices in the IBRNet/OpenCV convention. C500 and A100 use the same fixed-rotation
FP16 checkpoint. The C500 image builds the Gaussian rasterizer for MetaX.
[Model weights](https://huggingface.co/ashawkey/LGM/tree/bc0097d24ffc5efc2e6a216edd579128f85f53ab) ·
[Rasterizer license](https://github.com/ashawkey/diff-gaussian-rasterization/blob/8829d14f814fccdaf840b7b0f3021a616583c0a1/LICENSE.md)

Build the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated render node.

Example inputs · [cube-view-0.png](../../../models/lgm/cube-view-0.png) · [cube-camera-0.txt](../../../models/lgm/cube-camera-0.txt) · [cube-view-1.png](../../../models/lgm/cube-view-1.png) · [cube-camera-1.txt](../../../models/lgm/cube-camera-1.txt) · [cube-view-2.png](../../../models/lgm/cube-view-2.png) · [cube-camera-2.txt](../../../models/lgm/cube-camera-2.txt) · [cube-view-3.png](../../../models/lgm/cube-view-3.png) · [cube-camera-3.txt](../../../models/lgm/cube-camera-3.txt)

```sh
bash tianyi/platforms/MUXI_C500/lgm/run.sh \
  --images /workspace/tianyi/models/lgm/cube-view-0.png \
           /workspace/tianyi/models/lgm/cube-view-1.png \
           /workspace/tianyi/models/lgm/cube-view-2.png \
           /workspace/tianyi/models/lgm/cube-view-3.png \
  --poses /workspace/tianyi/models/lgm/cube-camera-0.txt \
          /workspace/tianyi/models/lgm/cube-camera-1.txt \
          /workspace/tianyi/models/lgm/cube-camera-2.txt \
          /workspace/tianyi/models/lgm/cube-camera-3.txt \
  --output /outputs/lgm.ply
```

The evaluation reconstructs 30 GSO objects and measures foreground PSNR on a fifth
view of each object. C500 scored **10.6309 dB** and A100 scored **10.6295 dB**.
[GSO evaluation](../../../../evaluation/gso_lgm/README.md)

```sh
python3 -m evaluation.gso_lgm.evaluate_MUXIC500 --model lgm
```

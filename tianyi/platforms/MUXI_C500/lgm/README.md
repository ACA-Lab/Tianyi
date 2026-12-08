# LGM on MetaX C500

LGM reconstructs a Gaussian splat from four RGB images and their camera-to-world
matrices in the IBRNet/OpenCV convention. C500 and A100 use the same fixed-rotation
FP16 checkpoint. The C500 image builds the Gaussian rasterizer for MetaX.
[Model weights](https://huggingface.co/ashawkey/LGM/tree/bc0097d24ffc5efc2e6a216edd579128f85f53ab) ·
[Rasterizer license](https://github.com/ashawkey/diff-gaussian-rasterization/blob/8829d14f814fccdaf840b7b0f3021a616583c0a1/LICENSE.md)

Build the shared C500 image, set `MUXI_RENDER_DEVICE` to the allocated render node
and put the four images and pose files in the input directory.

```sh
TIANYI_ASSET_DIR=/path/to/inputs bash tianyi/platforms/MUXI_C500/lgm/run.sh \
  --images /assets/view0.png /assets/view1.png /assets/view2.png /assets/view3.png \
  --poses /assets/pose0.txt /assets/pose1.txt /assets/pose2.txt /assets/pose3.txt \
  --output /outputs/lgm.ply
```

The evaluation reconstructs 30 GSO objects and measures foreground PSNR on a fifth
view of each object. C500 scored **10.6309 dB** and A100 scored **10.6295 dB**.
[GSO evaluation](../../../../evaluation/gso_lgm/README.md)

```sh
python3 -m evaluation.gso_lgm.evaluate_MUXIC500 --model lgm
```

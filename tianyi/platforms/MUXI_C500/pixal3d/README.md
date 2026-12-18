# Pixal3D on MetaX C500

[Pixal3D](https://github.com/TencentARC/Pixal3D) reconstructs a textured
3D mesh from one image. The [A100 runner](../../../models/pixal3d/infer.py)
downloads [Pixal3D](https://huggingface.co/TencentARC/Pixal3D),
[DINOv3](https://modelscope.cn/models/facebook/dinov3-vitl16-pretrain-lvd1689m)
and [NAF](https://github.com/valeoai/NAF) on first use.

## Inference

Build the [C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and
set `MUXI_RENDER_DEVICE` to your render node. Save an image with a prepared
foreground or an alpha channel as `outputs/object.png`.

```sh
bash tianyi/platforms/MUXI_C500/pixal3d/run.sh \
  --image /outputs/object.png --output /outputs/object.glb --seed 42
```

The low-memory pipeline runs eight steps per stage at resolution 1024
with a 0.2-radian field of view. It exports a GLB with a 4096 × 4096
material texture. Mesh queries, UV rasterization and texture filling
run on the CPU.

## Evaluation

The [GSO evaluation](../../../../evaluation/gso_pixal3d/README.md) downloads
one registered view and the corresponding reference mesh. It reports
Chamfer-L1 after rigid alignment.

```sh
bash tianyi/platforms/MUXI_C500/pixal3d/run.sh --evaluate
```

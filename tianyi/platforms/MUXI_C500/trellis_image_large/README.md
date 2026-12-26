# TRELLIS Image Large on MetaX C500

TRELLIS Image Large reconstructs a 3D mesh from a foreground image. Supply an RGBA image with the foreground mask in its alpha channel. C500 and A100 use the same checkpoint, seed 42 and eight steps in each sampling stage. On C500, the DINOv2 patch projection runs in FP32 on the CPU to reduce numerical differences. [TRELLIS weights](https://huggingface.co/JeffreyXiang/TRELLIS-image-large/tree/25e0d31ffbebe4b5a97464dd851910efc3002d96)

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the allocated render node. The first run downloads the model and DINOv2 weights.

Example input · [mug.png](../../../models/trellis_image_large/mug.png)

```bash
bash tianyi/platforms/MUXI_C500/trellis_image_large/run.sh \
  --image /workspace/tianyi/models/trellis_image_large/mug.png \
  --output /outputs/mesh.ply
```

The [HY3D-Bench evaluation](../../../../evaluation/hy3d_test_object/README.md) uses the front render of the selected test object and scores the mesh with Chamfer-L1 after rigid alignment.

```bash
python3 -m evaluation.hy3d_test_object.evaluate_MUXIC500 --model trellis_image_large
```

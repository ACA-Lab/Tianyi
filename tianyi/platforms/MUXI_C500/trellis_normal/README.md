# TRELLIS Normal v0.1 on MetaX C500

TRELLIS Normal reconstructs a 3D mesh from an RGBA camera-space normal map. The alpha channel supplies the foreground mask. C500 runs the same checkpoint and 12 steps per sampling stage as A100. [Stable-X weights](https://huggingface.co/Stable-X/trellis-normal-v0-1/tree/fdfac1d0e0cb3f86adcac69239c1abdd82228e17)

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to your allocated card. The first run downloads the checkpoint and DINOv2 weights.

Example input · [mug-normals.png](../../../models/trellis_normal/mug-normals.png)

```bash
bash tianyi/platforms/MUXI_C500/trellis_normal/run.sh \
  --image /workspace/tianyi/models/trellis_normal/mug-normals.png \
  --output /outputs/mesh.ply
```

The [HY3D-Bench evaluation](../../../../evaluation/hy3d_test_object/README.md) uses the view-zero normal map of the selected test object and measures Chamfer-L1 after rigid alignment.

```bash
python3 -m evaluation.hy3d_test_object.evaluate_MUXIC500 --model trellis_normal
```

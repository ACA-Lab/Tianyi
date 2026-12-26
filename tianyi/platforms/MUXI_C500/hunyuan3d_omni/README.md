# Hunyuan3D-Omni on MetaX C500

Hunyuan3D-Omni reconstructs a mesh from an image and normalized bounding-box
extents. The C500 and A100 launchers share the FP16 inference function. The
evaluation uses seed 42, 12 Euler steps, guidance 4.5, and octree resolution 256.
[Checkpoint and license](https://huggingface.co/tencent/Hunyuan3D-Omni/tree/70e803bfb4e127d534049d8ab8c8cb511780d485)

Build the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated
card's render node. Give the three box dimensions relative to the longest side.

Example input · [input.png](../../../models/hunyuan3d_omni/input.png)

```sh
bash tianyi/platforms/MUXI_C500/hunyuan3d_omni/run.sh \
  --image /workspace/tianyi/models/hunyuan3d_omni/input.png \
  --bbox 0.95 0.95 1 --output /outputs/mesh.glb
```

The evaluation uses the reference mesh extents as the box condition and
reports Chamfer-L1 on one HY3D-Bench test object.
[Evaluation](../../../../evaluation/hy3d_omni_bbox/README.md)

```sh
python3 -m evaluation.hy3d_omni_bbox.evaluate_MUXIC500 --model hunyuan3d_omni
```

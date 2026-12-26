# Stable Point Aware 3D on MetaX C500

Powered by Stability AI. Stable Point Aware 3D predicts a point cloud from
one image and uses it to reconstruct a textured mesh. The C500 launcher uses
the [A100 pipeline](../../../models/stable_point_aware_3d/infer.py) with BF16
autocast, low VRAM mode and a 512-pixel texture.

## Inference

Use the shared C500 image and set `MUXI_RENDER_DEVICE` to the assigned render
node. Request access to [Stable Point Aware 3D](https://huggingface.co/stabilityai/stable-point-aware-3d)
and set `HF_TOKEN` for that account. The first run downloads the checkpoint,
[DINOv2 Large](https://huggingface.co/facebook/dinov2-large) and the OpenAI
CLIP weights used by [AlphaCLIP](https://github.com/SunzeY/AlphaCLIP).

Example input · [mug.png](../../../models/stable_point_aware_3d/mug.png)

```sh
bash tianyi/platforms/MUXI_C500/stable_point_aware_3d/run.sh \
  --image /workspace/tianyi/models/stable_point_aware_3d/mug.png \
  --output /outputs/mesh.glb \
  --points /outputs/points.ply
```

## Evaluation

The [GSO evaluation](../../../../evaluation/gso_spar3d/README.md#metax-c500)
reconstructs the tableware set from a masked image and compares the mesh
with its registered scan using Chamfer-L1.

```sh
python3 -m evaluation.gso_spar3d.evaluate_MUXIC500
```

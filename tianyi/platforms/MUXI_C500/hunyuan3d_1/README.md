# Hunyuan3D-1 Standard on MetaX C500

Hunyuan3D-1 reconstructs a vertex-colored mesh from one RGB image.
[U2Net](https://github.com/danielgatis/rembg) removes the background
on CPU. The [standard model](https://huggingface.co/tencent/Hunyuan3D-1)
generates six views in 50 steps with guidance 2. SVRM then reconstructs
a mesh with a target of 10,000 faces.

## Inference

Use the shared C500 image and set `MUXI_RENDER_DEVICE` to the assigned
render node. The launcher downloads
the weights and runs the [A100 pipeline](../../../models/hunyuan3d_1/infer.py)
with MACA's A100 random number mode.

Example input · [mug.png](../../../models/hunyuan3d_1/mug.png)

```sh
bash tianyi/platforms/MUXI_C500/hunyuan3d_1/run.sh \
  --image /workspace/tianyi/models/hunyuan3d_1/mug.png --output-dir /outputs/hunyuan3d1
```

The mesh is saved as `outputs/hunyuan3d1/mesh_vertex_colors.obj`.
The [Tencent Hunyuan Non-Commercial License Agreement](https://huggingface.co/tencent/Hunyuan3D-1/blob/main/LICENSE.txt)
applies.

## Evaluation

The [GSO evaluation](../../../../evaluation/gso_hunyuan3d_1/README.md)
uses ten objects with verified scan transforms. It reports per-object
and mean Chamfer-L1 in `outputs/hunyuan3d_1/gso_hunyuan3d_1/metrics.json`.

```sh
python3 -m evaluation.gso_hunyuan3d_1.evaluate_MUXIC500 --model hunyuan3d_1
```

# WaLa-SV-1B on MetaX C500

WaLa-SV-1B reconstructs a wavelet-based 3D mesh from one image and exports it
as an OBJ file. It downloads the Autodesk checkpoint and Meta's DINOv2 weights
on first use. The Autodesk Non-Commercial License (3D Generative) v1.0 applies.
[Model card](https://huggingface.co/ADSKAILab/WaLa-SV-1B)

Build the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated render
node. The shared
[launcher](../../../models/wala_sv_1b/infer.py) uses 100 steps, guidance
scale 3.0 and seed 42 by default.

Example input · [mug.png](../../../models/wala_sv_1b/mug.png)

```sh
bash tianyi/platforms/MUXI_C500/wala_sv_1b/run.sh \
  --image /workspace/tianyi/models/wala_sv_1b/mug.png --output /outputs/mesh.obj
```

On both platforms, the GSO evaluator uses five steps, guidance scale 1.8 and
seed 42 for each of five objects. It compares meshes using symmetric
Chamfer-L1 after alignment. [Evaluation](../../../../evaluation/gso_wala/README.md)

```sh
python3 -m evaluation.gso_wala.evaluate_MUXIC500
```

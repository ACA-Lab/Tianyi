# WaLa-SV-1B on MetaX C500

WaLa-SV-1B reconstructs a wavelet-based 3D mesh from one image and exports it
as an OBJ file. It downloads the Autodesk checkpoint and Meta's DINOv2 weights
on first use. The Autodesk Non-Commercial License (3D Generative) v1.0 applies.
[Model card](https://huggingface.co/ADSKAILab/WaLa-SV-1B)

Build the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated render
node.

```sh
TIANYI_ASSET_DIR=/path/to/images bash tianyi/platforms/MUXI_C500/wala_sv_1b/run.sh \
  --image /assets/input.png --output /outputs/mesh.obj --seed 42 --scale 1.8 --steps 5
```

Evaluation uses five Google Scanned Objects with the same seed, scale and step
count as A100. It compares reconstructed and reference meshes using symmetric
Chamfer-L1 after alignment. [Evaluation](../../../../evaluation/gso_wala/README.md)

```sh
python3 -m evaluation.gso_wala.evaluate_MUXIC500
```

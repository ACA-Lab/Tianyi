# InstantMesh on MetaX C500

[InstantMesh](https://huggingface.co/TencentARC/InstantMesh) reconstructs a
vertex-colored OBJ from a single image. Zero123++ generates six views on
C500, then InstantMesh Large builds the mesh in FP32 on the CPU. Both
stages use the [same Hugging Face checkpoints as A100](../../../models/instantmesh/config.json).

## Inference

Follow the
[one-time table export](../pyramid_flow_sd3/README.md#inference) to put
`a100-trig.npz` in `outputs/`. This table gives the device noise the same
sine and cosine rounding as A100. Set `MUXI_RENDER_DEVICE` to the assigned
render node and run from the repository root.

Example input · [mug.png](../../../models/instantmesh/mug.png)

```sh
export TIANYI_ASSET_DIR="$PWD/outputs"
bash tianyi/platforms/MUXI_C500/instantmesh/run.sh \
  --image /workspace/tianyi/models/instantmesh/mug.png --output /outputs/mesh.obj \
  --seed 42 \
  --steps 8
```

The runner saves the six views in `outputs/mesh.views.png` and the mesh in
`outputs/mesh.obj`.

## Evaluation

Keep `TIANYI_ASSET_DIR` set. The [GSO evaluation](../../../../evaluation/gso_instantmesh/README.md)
downloads ten registered objects and compares the reconstructed surfaces
with the reference meshes.

```sh
python3 -m evaluation.gso_instantmesh.evaluate_MUXIC500 --model instantmesh
```

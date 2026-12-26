# TRELLIS.2-4B on MetaX C500

TRELLIS.2 creates a 512³ O-Voxel asset from one image. This entry uses the
[published checkpoints](https://huggingface.co/microsoft/TRELLIS.2-4B/tree/af44b45f2e35a493886929c6d786e563ec68364d),
seed 42, and the same 12-step samplers as A100. The NPZ contains the mesh
and its sparse voxel attributes.

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the allocated render node. From the repository root, run

Example input · [mug.png](../../../models/trellis2_4b/mug.png)

```sh
tianyi/platforms/MUXI_C500/trellis2_4b/run.sh \
  --image /workspace/tianyi/models/trellis2_4b/mug.png --output /outputs/trellis2.npz
```

## Evaluation

The [GSO tableware evaluation](../../../../evaluation/gso_ovoxel/README.md)
compares the generated surface with the reference mesh.

```sh
TIANYI_MUXI_PYTHONPATH=/opt/tianyi/trellis2:/opt/tianyi/trellis2/o-voxel:/opt/tianyi/trellis2/deps \
  bash scripts/run_muxic500.sh -m evaluation.gso_ovoxel.evaluate_MUXIC500 \
  --model trellis2_4b --output-dir /outputs/trellis2_4b/gso_ovoxel_muxic500
```

# TRELLIS.2-4B on MetaX C500

TRELLIS.2 creates a 512³ O-Voxel asset from one image. This entry uses the
[published checkpoints](https://huggingface.co/microsoft/TRELLIS.2-4B/tree/af44b45f2e35a493886929c6d786e563ec68364d),
seed 42, and the same 12-step samplers as A100. The NPZ contains the mesh
and its sparse voxel attributes.

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500),
set `MUXI_RENDER_DEVICE` to the allocated render node and place the input
in `outputs/object.png`. From the repository root, run

```sh
tianyi/platforms/MUXI_C500/trellis2_4b/run.sh \
  --image /outputs/object.png --output /outputs/trellis2.npz
```

The [GSO tableware evaluation](../../../../evaluation/gso_ovoxel/README.md)
compares the generated surface with the reference mesh.

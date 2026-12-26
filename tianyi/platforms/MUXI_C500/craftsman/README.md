# CraftsMan v1.5 on MetaX C500

CraftsMan reconstructs an OBJ mesh from one image. The launcher downloads the published checkpoint, uses 25 denoising steps with guidance 7.5, and extracts the mesh at depth 7. RGB inputs use opaque alpha, and RGBA inputs retain their mask. [Author source](https://github.com/HKUST-SAIL/CraftsMan3D) · [Checkpoint](https://huggingface.co/craftsman3d/craftsman/tree/df4ddf7544cc2e75c5d24cb8605d8e91f0fa4abc)

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the allocated render node.

Example input · [mug.png](../../../models/craftsman/mug.png)

```sh
bash tianyi/platforms/MUXI_C500/craftsman/run.sh \
  --image /workspace/tianyi/models/craftsman/mug.png --output /outputs/craftsman.obj \
  --seed 417
```

The [GSO evaluation](../../../../evaluation/gso_craftsman/README.md) reconstructs 30 objects and reports squared Chamfer distance for the 27 objects with qualified reference alignment.

```sh
python3 -m evaluation.gso_craftsman.evaluate_MUXIC500
```

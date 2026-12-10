# CraftsMan v1.5

[CraftsMan](https://github.com/HKUST-SAIL/CraftsMan3D) reconstructs a mesh from one image. The launcher uses one A100, the shared CUDA 12.4 image, and the pinned [CraftsMan checkpoint](https://huggingface.co/craftsman3d/craftsman). RGB inputs use an opaque alpha channel. Images with transparency retain their mask.

Example input · [mug.png](mug.png)

```bash
tianyi/models/craftsman/run.sh --image /workspace/tianyi/models/craftsman/mug.png --output outputs/craftsman.obj
```

See the [GSO evaluation](../../../evaluation/gso_craftsman/) for the archived benchmark.

# ObjectVGGT on MetaX C500

ObjectVGGT predicts dense geometry and camera parameters from multiple RGBA views of an object. Both platforms use the original checkpoint and BF16 autocast. [Model weights](https://huggingface.co/Stable-X/vggt-object-v0-1/tree/aac569c280b52ccda1c84a81cd0e27e947bc2cf5)

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the allocated render node.

Example inputs · [mug-back.png](../../../models/object_vggt/mug-back.png) · [mug-left.png](../../../models/object_vggt/mug-left.png) · [mug-right.png](../../../models/object_vggt/mug-right.png) · [mug.png](../../../models/object_vggt/mug.png)

```sh
bash tianyi/platforms/MUXI_C500/object_vggt/run.sh \
  --images /workspace/tianyi/models/object_vggt/mug.png \
           /workspace/tianyi/models/object_vggt/mug-right.png \
           /workspace/tianyi/models/object_vggt/mug-back.png \
           /workspace/tianyi/models/object_vggt/mug-left.png \
  --output /outputs/object_vggt/prediction.npz
```

The [Dora-5 evaluation](../../../../evaluation/dora_object_vggt/README.md) renders four views of each of five meshes and measures relative camera rotation accuracy across 30 view pairs.

```sh
python3 -m evaluation.dora_object_vggt.evaluate_MUXIC500
```

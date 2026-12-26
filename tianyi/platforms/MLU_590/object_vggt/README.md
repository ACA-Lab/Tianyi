# ObjectVGGT on MLU590

[ObjectVGGT](https://huggingface.co/Stable-X/vggt-object-v0-1/tree/aac569c280b52ccda1c84a81cd0e27e947bc2cf5) estimates camera poses, depth and 3D points from multiple views of an object. The launcher downloads the pinned checkpoint and uses the author's alpha-aware preprocessing with BF16 autocast.

## Inference

Example inputs · [mug-back.png](../../../models/object_vggt/mug-back.png) · [mug-left.png](../../../models/object_vggt/mug-left.png) · [mug-right.png](../../../models/object_vggt/mug-right.png) · [mug.png](../../../models/object_vggt/mug.png)

```bash
tianyi/platforms/MLU_590/object_vggt/run.sh \
  --images /workspace/tianyi/models/object_vggt/mug.png \
           /workspace/tianyi/models/object_vggt/mug-right.png \
           /workspace/tianyi/models/object_vggt/mug-back.png \
           /workspace/tianyi/models/object_vggt/mug-left.png \
  --output /outputs/prediction.npz
```

## Evaluation

```bash
python3 evaluation/dora_object_vggt/evaluate_MLU590.py --model object_vggt
```

The evaluation renders four views of each of five [Dora Level 1 meshes](../../../../evaluation/dora_object_vggt/README.md). In both archived runs, 25 of the 30 relative rotations had error below 15°.

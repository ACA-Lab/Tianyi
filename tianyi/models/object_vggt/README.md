# ObjectVGGT

Predict camera parameters, depth and world points from ordered object views. The launcher downloads the pinned ObjectVGGT checkpoint and uses ReconViaGen’s alpha-aware image preprocessing on one A100 with BF16 autocast. [Checkpoint](https://huggingface.co/Stable-X/vggt-object-v0-1/tree/aac569c280b52ccda1c84a81cd0e27e947bc2cf5) · [Author source](https://github.com/GAP-LAB-CUHK-SZ/ReconViaGen/tree/f6720923260927333e22761fa722144d214733d9/wheels/vggt)

Example inputs · [mug-back.png](mug-back.png) · [mug-left.png](mug-left.png) · [mug-right.png](mug-right.png) · [mug.png](mug.png)

```bash
GPU_ID=0 tianyi/models/object_vggt/run.sh \
  --images /workspace/tianyi/models/object_vggt/mug.png /workspace/tianyi/models/object_vggt/mug-right.png /workspace/tianyi/models/object_vggt/mug-back.png /workspace/tianyi/models/object_vggt/mug-left.png \
  --output /outputs/object_cameras.npz
```

See the [Dora-5 evaluation](../../../evaluation/dora_object_vggt/) for the rendered fixtures and relative rotation scoring.

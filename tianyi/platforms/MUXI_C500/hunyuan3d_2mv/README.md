# Hunyuan3D-2mv on MetaX C500

Hunyuan3D-2mv reconstructs a mesh from labeled front, left, and back images.
C500 and A100 share the inference function and use the public FP16 weights,
seed 42, 30 steps, octree resolution 380, and 20,000 queries per chunk.
[Checkpoint and license](https://huggingface.co/tencent/Hunyuan3D-2mv/tree/3a761b539b29fe4ff64714813aa9560fd66f5de0)

Build the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated card's
render node.

Example inputs · [mug-back.png](../../../models/hunyuan3d_2mv/mug-back.png) · [mug-left.png](../../../models/hunyuan3d_2mv/mug-left.png) · [mug.png](../../../models/hunyuan3d_2mv/mug.png)

```sh
bash tianyi/platforms/MUXI_C500/hunyuan3d_2mv/run.sh \
  --front /workspace/tianyi/models/hunyuan3d_2mv/mug.png \
  --left /workspace/tianyi/models/hunyuan3d_2mv/mug-left.png \
  --back /workspace/tianyi/models/hunyuan3d_2mv/mug-back.png --output /outputs/mesh.glb
```

Evaluation uses three views of one HY3D-Bench test object and reports
Chamfer-L1 after rigid alignment.
[Evaluation](../../../../evaluation/hy3d_test_object/README.md)

```sh
python3 -m evaluation.hy3d_test_object.evaluate_MUXIC500 --model hunyuan3d_2mv
```

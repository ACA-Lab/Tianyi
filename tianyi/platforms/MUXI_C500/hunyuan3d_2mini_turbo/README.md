# Hunyuan3D-2mini Turbo on MetaX C500

Hunyuan3D-2mini Turbo reconstructs a mesh from a single foreground image.
The two launchers use the author's FP16 Turbo checkpoint with seed 42,
five steps, and an octree resolution of 380.
[Checkpoint and license](https://huggingface.co/tencent/Hunyuan3D-2mini/tree/f90a0f7df7d5e6f71109cf333f6a95a0ae3194a6)

Build the shared C500 image and select a render node with `MUXI_RENDER_DEVICE`.

Example input · [mug.png](../../../models/hunyuan3d_2mini_turbo/mug.png)

```sh
bash tianyi/platforms/MUXI_C500/hunyuan3d_2mini_turbo/run.sh \
  --image /workspace/tianyi/models/hunyuan3d_2mini_turbo/mug.png \
  --output /outputs/object.glb
```

The HY3D-Bench evaluation reconstructs the selected test object from its front
view and reports symmetric Chamfer-L1 after rigid alignment.
[Evaluation](../../../../evaluation/hy3d_test_object/README.md)

```sh
python3 -m evaluation.hy3d_test_object.evaluate_MUXIC500 --model hunyuan3d_2mini_turbo
```

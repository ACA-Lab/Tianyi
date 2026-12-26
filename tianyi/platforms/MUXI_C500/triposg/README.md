# TripoSG on MetaX C500

TripoSG reconstructs a mesh from one RGBA image. It crops the foreground
and pads it on white before generating the mesh. Both launchers use FP16,
2,048 tokens, 50 steps, guidance 7, seed 42, and octree depths 7 and 8.
[Checkpoint and license](https://huggingface.co/VAST-AI/TripoSG/tree/2c1c516d22d58db486a058d98d31bb6177344e06)

Build the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated
render node.

Example input · [mug.png](../../../models/triposg/mug.png)

```sh
bash tianyi/platforms/MUXI_C500/triposg/run.sh \
  --image /workspace/tianyi/models/triposg/mug.png --output /outputs/object.obj
```

The HY3D-Bench evaluation uses the selected object's front render and
reports symmetric Chamfer-L1 after rigid alignment.
[Evaluation](../../../../evaluation/hy3d_test_object/README.md)

```sh
python3 -m evaluation.hy3d_test_object.evaluate_MUXIC500 --model triposg
```

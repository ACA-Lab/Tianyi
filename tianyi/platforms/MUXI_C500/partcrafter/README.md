# PartCrafter on MetaX C500

PartCrafter reconstructs three 3D parts from one image. The launcher saves
the individual OBJ files alongside the combined mesh. Both platforms use
FP16 weights, 1,024 tokens per part, 50 steps, guidance 7, seed 2239, and the
hierarchical decoder. [Checkpoint and license](https://huggingface.co/wgsxm/PartCrafter/tree/69a0ffc1dad5e48e7e5ed91c0609f2b1276eb31f)

Build the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated card's
render node.

Example input · [mug.png](../../../models/partcrafter/mug.png)

```sh
bash tianyi/platforms/MUXI_C500/partcrafter/run.sh \
  --image /workspace/tianyi/models/partcrafter/mug.png --output /outputs/object.obj
```

The evaluation measures Chamfer-L1 between the combined mesh and the full
reference mesh for one HY3D-Bench test object.
[Evaluation](../../../../evaluation/hy3d_test_object/README.md)

```sh
python3 -m evaluation.hy3d_test_object.evaluate_MUXIC500 --model partcrafter
```

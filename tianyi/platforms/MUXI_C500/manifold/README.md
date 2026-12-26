# ManiFold on MetaX C500

ManiFold reconstructs a 3D mesh from one RGBA image. Use the alpha channel
to separate the foreground from the background. The C500 and A100 launchers
use the same checkpoint, seed 42 and eight steps in each sampling stage.

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500)
and set `MUXI_RENDER_DEVICE` to the allocated render node. Set `HF_TOKEN`
for an account with access to [ManiFold](https://huggingface.co/SVECTOR-CORPORATION/ManiFold).
The first run downloads the checkpoint and Meta's DINOv2 encoder weights.

The mesh is saved to `outputs/mesh.ply`.

Example input · [mug.png](../../../models/manifold/mug.png)

```bash
bash tianyi/platforms/MUXI_C500/manifold/run.sh \
  --image /workspace/tianyi/models/manifold/mug.png --output /outputs/mesh.ply
```

The [HY3D-Bench evaluation](../../../../evaluation/hy3d_test_object/README.md)
downloads the front view and reference mesh for one test object and measures
Chamfer-L1 after rigid alignment.

```bash
python3 -m evaluation.hy3d_test_object.evaluate_MUXIC500 --model manifold
```

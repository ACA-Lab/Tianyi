# VFusion3D on MetaX C500

VFusion3D reconstructs a colored OBJ mesh from a single image. Both launchers
use the FP32 Meta checkpoint, resize the RGB input to 512 × 512, and extract
the surface on a 128³ grid using the demo camera.
[Checkpoint and license](https://huggingface.co/facebook/vfusion3d/tree/0aeeaaca12806a10d7ba326992f84b0922f41188)

Build the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated render
node.

Example input · [mug.png](../../../models/vfusion3d/mug.png)

```sh
bash tianyi/platforms/MUXI_C500/vfusion3d/run.sh \
  --image /workspace/tianyi/models/vfusion3d/mug.png --output /outputs/mesh.obj \
  --seed 42
```

Evaluation reconstructs five Google Scanned Objects with seeds 42–46 and
scores symmetric Chamfer-L1 after rigid alignment.
[Evaluation](../../../../evaluation/gso_vfusion/README.md)

```sh
python3 -m evaluation.gso_vfusion.evaluate_MUXIC500 --model vfusion3d
```

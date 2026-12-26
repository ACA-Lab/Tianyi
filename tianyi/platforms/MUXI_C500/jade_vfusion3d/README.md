# Jade VFusion3D on MetaX C500

Jade Choghari's VFusion3D checkpoint reconstructs a colored OBJ mesh from
one RGB image. It uses the same weights and camera as Meta's VFusion3D.
The launcher runs in FP32 with a 512 × 512 input and a 128³ mesh grid.
[Checkpoint and license](https://huggingface.co/jadechoghari/vfusion3d/tree/463bceac053a87999d40bfb2ce921683d680b060)

Build the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated render
node.

```sh
TIANYI_ASSET_DIR=/path/to/images bash tianyi/platforms/MUXI_C500/jade_vfusion3d/run.sh \
  --image /assets/input.png --output /outputs/mesh.obj --seed 42
```

The evaluation uses five Google Scanned Objects with seeds 42–46. It reports
symmetric Chamfer-L1 after rigid alignment.
[Evaluation](../../../../evaluation/gso_vfusion/README.md)

```sh
python3 -m evaluation.gso_vfusion.evaluate_MUXIC500 --model jade_vfusion3d
```

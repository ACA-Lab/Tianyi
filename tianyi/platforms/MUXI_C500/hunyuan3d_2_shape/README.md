# Hunyuan3D-2 shape generation on MetaX C500

Hunyuan3D-2 reconstructs an untextured mesh from a foreground image. C500
uses the same FP16 weights, seed 42, 50 steps, guidance 5, and octree resolution
384 as A100. The C500 entry uses a Philox-compatible initial draw for the shape
pipeline. [Shape weights and license](https://huggingface.co/tencent/Hunyuan3D-2/tree/9cd649ba6913f7a852e3286bad86bfa9a2d83dcf)

Build the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated
card's render node.

Example input · [mug.png](../../../models/hunyuan3d_2_shape/mug.png)

```sh
bash tianyi/platforms/MUXI_C500/hunyuan3d_2_shape/run.sh \
  --image /workspace/tianyi/models/hunyuan3d_2_shape/mug.png \
  --output /outputs/shape.glb
```

The evaluation uses the masked tableware rendering and the original Google
Scanned Objects mesh. It reports Chamfer-L1 after rigid alignment.
[Evaluation](../../../../evaluation/gso_tableware/README.md)

```sh
python3 -m evaluation.gso_tableware.evaluate_MUXIC500 --model hunyuan3d_2_shape
```

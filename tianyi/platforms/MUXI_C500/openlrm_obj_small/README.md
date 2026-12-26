# OpenLRM Objaverse Small on MetaX C500

[OpenLRM Small](https://huggingface.co/zxhezexin/openlrm-small-obj-1.0)
reconstructs a colored mesh from a single image. The FP32 pipeline
encodes a 224 × 224 image with [DINO ViT-B/16](https://huggingface.co/facebook/dino-vitb16)
and extracts the surface on a 384³ grid at density threshold 3.

## Inference

Use the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated
render node. The launcher
downloads both checkpoints and writes a PLY mesh.

Example input · [mug.png](../../../models/openlrm_obj_small/mug.png)

```sh
bash tianyi/platforms/MUXI_C500/openlrm_obj_small/run.sh \
  --image /workspace/tianyi/models/openlrm_obj_small/mug.png \
  --output /outputs/tableware.ply
```

## Evaluation

The [GSO tableware evaluation](../../../../evaluation/gso_tableware/README.md)
reconstructs one object from view 0. It compares the generated mesh with
the scan using normalized symmetric Chamfer distance. Lower is better.

```sh
python3 -m evaluation.gso_tableware.evaluate_MUXIC500 --model openlrm_obj_small
```

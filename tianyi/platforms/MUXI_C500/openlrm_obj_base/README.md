# OpenLRM Objaverse Base on MetaX C500

OpenLRM reconstructs a colored 3D mesh from one image. This runner uses the authors' Objaverse Base checkpoint and DINO ViT-B/16 weights. Both platforms use FP32, a 224-pixel source image, and a 384-point marching-cubes grid per axis. [Checkpoint](https://huggingface.co/zxhezexin/openlrm-base-obj-1.0/tree/64f8bc9c3ea6210027739b6e2ea2a54e3506997d)

Build the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated render node. For an RGBA image, OpenLRM composites transparent areas over white before encoding. [C500 image](../../../../dockerfiles/Dockerfile_MUXIC500)

Example input · [mug.png](../../../models/openlrm_obj_base/mug.png)

```sh
bash tianyi/platforms/MUXI_C500/openlrm_obj_base/run.sh \
  --image /workspace/tianyi/models/openlrm_obj_base/mug.png \
  --output /outputs/tableware.ply
```

The evaluation reconstructs one Google Scanned Objects tableware scene and measures the normalized symmetric Chamfer distance to its reference mesh. The archived scores were 0.018158 on C500 and 0.018075 on A100. [Dataset and scoring](../../../../evaluation/gso_tableware/README.md)

```sh
python3 -m evaluation.gso_tableware.evaluate_MUXIC500 --model openlrm_obj_base
```

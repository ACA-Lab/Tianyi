# OpenLRM Objaverse Large on MetaX C500

OpenLRM Objaverse Large builds a colored surface mesh from a single image. The C500 runner reuses the A100 model loader, including the public DINO ViT-B/16 encoder, and uses the same FP32 reconstruction and 384-point mesh grid per axis. [Checkpoint](https://huggingface.co/zxhezexin/openlrm-large-obj-1.0/tree/6e3fcc1d3e18652511caf4199b09c14d6befb8a3)

Build the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated render node. Place the source image under `outputs/` and run the command from the repository root to write the colored PLY. [C500 image](../../../../dockerfiles/Dockerfile_MUXIC500)

```sh
bash tianyi/platforms/MUXI_C500/openlrm_obj_large/run.sh \
  --image /outputs/input.png --output /outputs/tableware.ply
```

The evaluation uses one masked RGB view of the Google Scanned Objects tableware scene. It aligns the meshes before calculating symmetric Chamfer distance. The archived distance was 0.020228 on C500 and 0.020243 on A100. [Dataset and scoring](../../../../evaluation/gso_tableware/README.md)

```sh
python3 -m evaluation.gso_tableware.evaluate_MUXIC500 --model openlrm_obj_large
```

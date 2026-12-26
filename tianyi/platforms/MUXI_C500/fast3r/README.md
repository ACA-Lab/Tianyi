# Fast3R ViT-Large 512 on MetaX C500

Fast3R estimates camera poses and focal lengths from multiple images. It uses the author's 512-pixel image loader, FP32 model weights with the author's FP16 autocast behavior, and 100 PnP iterations. The first view's global point map provides the initial focal estimate. [Published checkpoint](https://huggingface.co/jedyang97/Fast3R_ViT_Large_512/tree/a2c770b768ceb3a53c36c4f7a3619db0413dc3a1) · [Author license](https://github.com/facebookresearch/fast3r/blob/33104d4b5b8df43795ecded236194958bbdac572/LICENSE)

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the allocated render node.

Example inputs · [kitchen-00.jpg](../../../models/fast3r/kitchen-00.jpg) · [kitchen-08.jpg](../../../models/fast3r/kitchen-08.jpg)

```sh
bash tianyi/platforms/MUXI_C500/fast3r/run.sh \
  --images /workspace/tianyi/models/fast3r/kitchen-00.jpg \
           /workspace/tianyi/models/fast3r/kitchen-08.jpg \
  --output /outputs/cameras.npz
```

The CO3D evaluation scores all 28 camera pairs in each of 50 eight-view scenes on the CPU. The archived scene-macro AUC@30° was 0.904654 on C500 and 0.910553 on A100. [Fast3R evaluation](../../../../evaluation/co3d_fast3r/README.md)

```sh
python3 -m evaluation.co3d_fast3r.evaluate_MUXIC500
```

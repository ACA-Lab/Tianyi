# FreeSplatter-S on MetaX C500

FreeSplatter-S estimates camera poses and focal lengths from two images.
The shared A100 implementation uses 512 × 512 center crops and ten PnP
iterations. On C500, attention uses PyTorch SDPA and the patch embedding
convolution runs in FP32.
[Author code](https://github.com/TencentARC/FreeSplatter/tree/70ef1ff0a8b618d80aab6eaad3cc580536da2ece) ·
[Model weights](https://huggingface.co/TencentARC/FreeSplatter/tree/728fad7e13bad72d7a47407be523fdb571832e08)

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500)
and set `MUXI_RENDER_DEVICE` to the assigned card's render node.

Example inputs · [kitchen-00.jpg](../../../models/freesplatter_scene/kitchen-00.jpg) · [kitchen-08.jpg](../../../models/freesplatter_scene/kitchen-08.jpg)

```sh
tianyi/platforms/MUXI_C500/freesplatter_scene/run.sh \
  --images /workspace/tianyi/models/freesplatter_scene/kitchen-00.jpg \
           /workspace/tianyi/models/freesplatter_scene/kitchen-08.jpg \
  --output /outputs/poses.npz
```

[CO3D evaluation](../../../../evaluation/co3d_freesplatter/README.md) uses
the same ten image pairs as A100. The pose AUC@20 was 0.64400 on C500 and
0.64299 on A100.

```sh
python3 -m evaluation.co3d_freesplatter.evaluate_MUXIC500 --model freesplatter_scene
```

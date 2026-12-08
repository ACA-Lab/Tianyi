# Fast3R on CO3D

Both platforms use the same 50 eight-view CO3D scenes. Fast3R predicts camera poses, then the author's CPU scorer measures relative rotation and translation on all 28 view pairs per scene. The final AUC@30° gives each scene equal weight. The output directory contains `metrics.json` and per-scene camera matrices. [CO3D download and scene selection](../co3d_pose/README.md)

Build the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated render node. [C500 setup](../../tianyi/platforms/MUXI_C500/whitebox_cartoonizer/README.md)

```sh
python3 -m evaluation.co3d_fast3r.evaluate_MUXIC500
```

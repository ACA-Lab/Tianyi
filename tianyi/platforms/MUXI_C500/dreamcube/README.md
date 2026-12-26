# DreamCube on MetaX C500

DreamCube generates RGB and Z-depth for six cubemap faces from one RGB-D view and
six directional prompts. Both launchers use the published sanity-testing checkpoint,
512-pixel faces, FP16 autocast, 50 steps, guidance 7.5 and depth scale 0.6.
[Author source](https://github.com/Yukun-Huang/DreamCube/tree/aa04a53c6542581b5b0a6faa575865d2d57b5243) ·
[Checkpoint](https://huggingface.co/KevinHuang/DreamCube/tree/c322e6db838567ac2fc6586d25c7fd381e7f1885)

Build the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated render node.
Supply front-view radial depth as a float32 EXR in meters.

Example inputs · [room-rgb.jpg](../../../models/dreamcube/room-rgb.jpg) · [room-radial.exr](../../../models/dreamcube/room-radial.exr) · [room-prompts.txt](../../../models/dreamcube/room-prompts.txt)

```sh
bash tianyi/platforms/MUXI_C500/dreamcube/run.sh \
  --front /workspace/tianyi/models/dreamcube/room-rgb.jpg \
  --depth /workspace/tianyi/models/dreamcube/room-radial.exr \
  --prompts /workspace/tianyi/models/dreamcube/room-prompts.txt \
  --output /outputs/cubemap.npz
```

The evaluation scores radial depth on the five unobserved faces of three
fixed Holo360D panoramas. See the [Holo360D evaluation](../../../../evaluation/holo360d_depth/README.md#metax-c500)
for the dataset and output paths.

```sh
python3 -m evaluation.holo360d_depth.evaluate_MUXIC500 --model dreamcube
```

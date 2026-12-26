# En3D human animation on MetaX C500

En3D applies skeletal motion to a textured 3D avatar. This example downloads the SwingDancing avatar and motion, generates a skeleton, and exports an animated GLB. Skeleton generation and Blender 3.1.2 run on CPU, as in the reference evaluation. [En3D source](https://github.com/menyifang/En3D) · [Example assets](https://huggingface.co/dylanebert/En3D-human-animation/tree/54b7826c0d32d7f813d13fc9347d0db77c19f63e)

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500), then run from the repository root.

```sh
bash tianyi/platforms/MUXI_C500/en3d_animation/run.sh \
  --output /outputs/en3d/swing_dancing.glb
```

The [export evaluation](../../../../evaluation/en3d_animation/README.md) checks the mesh, skin, animation, and channel counts against the reference.

```sh
python3 -m evaluation.en3d_animation.evaluate_MUXIC500 outputs/en3d/swing_dancing.glb
```

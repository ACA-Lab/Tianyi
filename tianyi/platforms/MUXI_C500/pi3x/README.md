# Pi3X on MetaX C500

Pi3X reconstructs scene geometry and camera poses from images. This setup uses RGB inputs with `with_prior=False`, the original FP32 checkpoint, BF16 autocast, and seed 42 on both platforms. [Author code](https://github.com/yyfz/Pi3) · [Model weights](https://huggingface.co/yyfz233/Pi3X/tree/bb1deea4d7423de5b30691739cb451a3f57dc1d5)

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500), set `MUXI_RENDER_DEVICE` to the allocated render node, and place the input images in the directory mounted as `/outputs`.

```sh
bash tianyi/platforms/MUXI_C500/pi3x/run.sh \
  --images /outputs/scene/000.jpg /outputs/scene/001.jpg \
  --output /outputs/pi3x/reconstruction.npz
```

The [CO3D-10 evaluation](../../../../evaluation/co3d10_pose/README.md) downloads ten scenes and scores relative camera pose with AUC@30°.

```sh
python3 -m evaluation.co3d10_pose.evaluate_MUXIC500 --model pi3x
```

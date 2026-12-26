# Pi3X on MetaX C500

Pi3X reconstructs scene geometry and camera poses from images. This setup uses RGB inputs with `with_prior=False`, the original FP32 checkpoint, BF16 autocast, and seed 42 on both platforms. [Author code](https://github.com/yyfz/Pi3) · [Model weights](https://huggingface.co/yyfz233/Pi3X/tree/bb1deea4d7423de5b30691739cb451a3f57dc1d5)

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the allocated render node.

Example inputs · [kitchen-00.jpg](../../../models/pi3x/kitchen-00.jpg) · [kitchen-08.jpg](../../../models/pi3x/kitchen-08.jpg)

```sh
bash tianyi/platforms/MUXI_C500/pi3x/run.sh \
  --images /workspace/tianyi/models/pi3x/kitchen-00.jpg \
           /workspace/tianyi/models/pi3x/kitchen-08.jpg \
  --output /outputs/pi3x/reconstruction.npz
```

The [CO3D-10 evaluation](../../../../evaluation/co3d10_pose/README.md) downloads ten scenes and scores relative camera pose with AUC@30°.

```sh
python3 -m evaluation.co3d10_pose.evaluate_MUXIC500 --model pi3x
```

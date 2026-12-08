# Pi3 on MetaX C500

Pi3 predicts camera poses, dense point maps, and confidence from a sequence of RGB images. Both platforms load the original FP32 checkpoint and infer with BF16 autocast. [Author code](https://github.com/yyfz/Pi3) · [Model weights](https://huggingface.co/yyfz233/Pi3/tree/ae722e7039287d0c8fde9f11f197f804f44b510c)

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500), set `MUXI_RENDER_DEVICE` to the allocated render node, and place the input images in the directory mounted as `/outputs`.

```sh
bash tianyi/platforms/MUXI_C500/pi3/run.sh \
  --images /outputs/scene/000.jpg /outputs/scene/001.jpg \
  --output /outputs/pi3/reconstruction.npz
```

The [CO3D-10 evaluation](../../../../evaluation/co3d10_pose/README.md) downloads ten scenes and scores relative camera pose with AUC@30°.

```sh
python3 -m evaluation.co3d10_pose.evaluate_MUXIC500 --model pi3
```

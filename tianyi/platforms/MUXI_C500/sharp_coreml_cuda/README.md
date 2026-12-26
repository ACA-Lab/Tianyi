# SHARP CoreML CUDA companion on MetaX C500

SHARP estimates a 3D Gaussian scene from one image and its calibrated focal
length. C500 and A100 use the same FP32 model and
[Apple SHARP weights](https://huggingface.co/apple/Sharp/tree/50753d96c1f7ad0bae4184ddfb6aa98bca975f29).
The command writes the scene as a PLY.

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the allocated render node. From the repository root, run

Example input · [castle.jpg](../../../models/sharp_coreml_cuda/castle.jpg)

```sh
tianyi/platforms/MUXI_C500/sharp_coreml_cuda/run.sh \
  --image /workspace/tianyi/models/sharp_coreml_cuda/castle.jpg \
  --focal-pixels 1446.165 --output /outputs/scene.ply
```

The [DTU evaluation](../../../../evaluation/sharp_dtu/README.md) uses a
single calibrated source and held-out target pair from scan 103.

```sh
python3 -m evaluation.sharp_dtu.evaluate_MUXIC500
```

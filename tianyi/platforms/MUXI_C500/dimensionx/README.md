# DimensionX on MetaX C500

[DimensionX](https://github.com/wenqsun/DimensionX) animates a still image
with an orbiting camera. This runner uses the orbit-left LoRA and
[CogVideoX-5B-I2V](https://huggingface.co/zai-org/CogVideoX-5b-I2V).
The [A100 inference code](../../../models/dimensionx/infer.py) merges the
adapter at scale 1/256 and generates the video in BF16 with dynamic CFG.

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the allocated render node. The runner downloads both checkpoints from Hugging Face.

Example input · [input.png](../../../models/dimensionx/input.png)

```sh
bash tianyi/platforms/MUXI_C500/dimensionx/run.sh \
  --image /workspace/tianyi/models/dimensionx/input.png \
  --prompt 'The camera orbits a ceramic mug.' \
  --seed 42 --output /outputs/orbit.mp4
```

The default run generates 49 frames in 50 steps and saves an 8 fps MP4.

## Evaluation

The [Neu3D diagnostic](../../../../evaluation/dimensionx_neu3d/README.md)
uses one 9-frame clip and 10 steps on both platforms. It compares three
decoded frames with two held-out images using polynomial KID.

```sh
python3 -m evaluation.dimensionx_neu3d.evaluate_MUXIC500
```

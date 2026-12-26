# DimensionX on MLU590

[DimensionX](https://github.com/wenqsun/DimensionX) animates a single photo
with a moving camera. This example uses the orbit-left LoRA at scale 1/256
with CogVideoX-5B-I2V.

## Inference

Build the [shared image](../../../../dockerfiles/README.md). The first run downloads the [base model](https://huggingface.co/zai-org/CogVideoX-5b-I2V)
and [adapter](https://huggingface.co/wenqsun/DimensionX) from Hugging Face.

Example input · [input.png](../../../models/dimensionx/input.png)

```bash
bash tianyi/platforms/MLU_590/dimensionx/run.sh \
  --image /workspace/tianyi/models/dimensionx/input.png \
  --prompt 'The camera orbits a ceramic mug.' \
  --seed 42 --output /outputs/orbit.mp4
```

The default run uses BF16, dynamic guidance and 50 DDIM steps. It produces
49 frames at 720 × 480 and saves the video at 8 fps.

## Evaluation

```bash
python3 evaluation/dimensionx_neu3d/evaluate_MLU590.py --model dimensionx
```

The [Neu3D coffee-martini sequence](https://huggingface.co/datasets/2inf/Neural-3D-Video-Dataset)
supplies one input from cam01. Both platforms use seed 42, 9 frames and
10 steps for this diagnostic. The CPU scorer compares frames 0, 4 and 8
with two held-out images from cam00 and writes the unpaired KID to
`outputs/dimensionx/neu3d/metrics.json`. The cameras and timestamps differ,
so this small sample cannot measure camera trajectory accuracy.

# Remade Squish on MetaX C500

Remade Squish adds a squashing effect to the subject in a video generated from a reference image.
The shared A100 workflow combines the scaled FP8 Wan2.1 I2V 14B base
with a LoRA at strength 1. It generates 33 frames at 480 × 320 and 8 fps
using 30 Euler steps, the simple schedule, CFG 6 and shift 5.
[Adapter weights](https://huggingface.co/Remade-AI/Squish/tree/1e0810850eac92c9a43cd7c7332df321f0d5bcc9) ·
[Base model and VAE](https://huggingface.co/Comfy-Org/Wan-2.1/tree/123acf1cc74bccbb9bfff8ac1ee72edc08c2341d)

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the assigned card's render node.

Example input · [bear.jpg](../../../models/remade_squish/bear.jpg)

```bash
tianyi/platforms/MUXI_C500/remade_squish/run.sh \
  --image /workspace/tianyi/models/remade_squish/bear.jpg \
  --prompt 'a brown bear in the water with a fish in its mouth' \
  --seed 42 --output /outputs/remade_squish.mp4
```

[VBench-I2V](../../../../evaluation/vbench_i2v/README.md) measures ten
dimensions across the same 15 images, prompts and seeds as A100. Each
benchmark prompt is used as supplied. The paired CPU scorer gave C500
0.74498 and A100 0.74511.

```bash
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model remade_squish
```

# Remade Explode on MetaX C500

Remade Explode animates a reference image using a visual-effect LoRA and
the scaled FP8 Wan2.1 I2V 14B base. The shared A100 workflow applies the
LoRA at strength 1 and generates 49 frames at 832 × 480 and 16 fps using
30 Euler steps, the simple schedule, CFG 6 and shift 5.
[Adapter weights](https://huggingface.co/Remade-AI/Explode/tree/bf9da953b780d86d966e4b67d1084fb252367b4c) ·
[Base model and VAE](https://huggingface.co/Comfy-Org/Wan-2.1/tree/123acf1cc74bccbb9bfff8ac1ee72edc08c2341d)

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the assigned card's render node.

Example input · [bear.jpg](../../../models/remade_explode/bear.jpg)

```bash
tianyi/platforms/MUXI_C500/remade_explode/run.sh \
  --image /workspace/tianyi/models/remade_explode/bear.jpg \
  --prompt 'a brown bear in the water with a fish in its mouth' \
  --seed 42 --output /outputs/explode.mp4
```

[VBench-I2V](../../../../evaluation/vbench_i2v/README.md) measures ten
dimensions across the same 15 images, prompts and seeds as A100. The paired
CPU scorer gave C500 0.81721 and A100 0.81413.

```bash
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model remade_explode
```

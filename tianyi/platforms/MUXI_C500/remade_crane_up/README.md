# Remade Crane Up on MetaX C500

Remade Crane Up animates a reference image with a rising camera movement.
The shared A100 workflow uses scaled FP8 Wan2.1 I2V 14B and applies the
Crane Up LoRA at strength 1. It produces 49 frames at 832 × 480 and 16 fps
using 30 Euler steps, the simple schedule, CFG 6 and shift 5.
[Adapter weights](https://huggingface.co/Remade-AI/Crane_up/tree/e3484eeca891aae176889e361ce3672a5c1dba51) ·
[Base model and VAE](https://huggingface.co/Comfy-Org/Wan-2.1/tree/123acf1cc74bccbb9bfff8ac1ee72edc08c2341d)

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the assigned card's render node.

Example input · [bear.jpg](../../../models/remade_crane_up/bear.jpg)

```bash
tianyi/platforms/MUXI_C500/remade_crane_up/run.sh \
  --image /workspace/tianyi/models/remade_crane_up/bear.jpg \
  --prompt 'a brown bear in the water with a fish in its mouth' \
  --seed 42 --output /outputs/crane-up.mp4
```

[VBench-I2V](../../../../evaluation/vbench_i2v/README.md) measures ten
dimensions across the same 15 images, prompts and seeds as A100. The
evaluator passes each benchmark prompt to the workflow as supplied. The
paired CPU scorer gave C500 0.77727 and A100 0.79811.

```bash
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model remade_crane_up
```

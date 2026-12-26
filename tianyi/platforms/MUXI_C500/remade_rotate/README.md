# Remade Rotate on MetaX C500

Remade Rotate is a Wan2.1 image-to-video LoRA for rotating the subject
of a reference image. The A100 and C500 workflows use ComfyUI 0.37 to
apply it at strength 1 to the scaled FP8 Wan2.1 I2V 14B checkpoint.
Both generate 33 frames at 480 × 320 and 8 fps with 30 Euler steps,
the simple schedule, CFG 6 and shift 5.
[Adapter weights](https://huggingface.co/Remade-AI/Rotate/tree/a3f0ef060a4c7405b4a49b859f2f40e9bfb85e76) ·
[Base weights](https://huggingface.co/Comfy-Org/Wan-2.1/tree/123acf1cc74bccbb9bfff8ac1ee72edc08c2341d)

## Inference

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the assigned card's render node.

Example input · [bear.jpg](../../../models/remade_rotate/bear.jpg)

```bash
tianyi/platforms/MUXI_C500/remade_rotate/run.sh \
  --image /workspace/tianyi/models/remade_rotate/bear.jpg \
  --prompt 'a brown bear in the water with a fish in its mouth' \
  --seed 42 --output /outputs/rotate.mp4
```

## Evaluation

[VBench-I2V](../../../../evaluation/vbench_i2v/README.md) uses the same
15 reference images and seeds as A100. It keeps each benchmark prompt
unchanged, without adding a rotation cue. The CPU scorer reports the
mean of ten dimensions. The benchmark uses 33 frames at 480 × 320 and
8 fps. The [author example](https://huggingface.co/Remade-AI/Rotate/tree/a3f0ef060a4c7405b4a49b859f2f40e9bfb85e76) uses 49 frames at 832 × 480 and 16 fps.

```bash
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model remade_rotate
```

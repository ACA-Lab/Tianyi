# Remade Matrix Shot on MetaX C500

[Matrix Shot](https://huggingface.co/Remade-AI/matrix-shot/tree/f27f77c222c79eaf27096612e0b6c2dd336af044)
adds a bullet-time camera move to a still image. The [A100 workflow](../../../models/remade_wan_i2v.json)
applies the LoRA at strength 1 to [Wan2.1 I2V 14B](https://huggingface.co/Comfy-Org/Wan-2.1/tree/123acf1cc74bccbb9bfff8ac1ee72edc08c2341d)
in scaled FP8. Both platforms generate 33 frames at 480 × 320 and 8 fps
with 30 Euler steps, the simple schedule, CFG 6 and shift 5.

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500)
and set `MUXI_RENDER_DEVICE` to the assigned card’s render node. For square images downscaled
by more than 20×, CLIP Vision uses a CPU bicubic filter with fused FP32
arithmetic to match CUDA rounding.

Example input · [bear.jpg](../../../models/remade_matrix_shot/bear.jpg)

```bash
tianyi/platforms/MUXI_C500/remade_matrix_shot/run.sh \
  --image /workspace/tianyi/models/remade_matrix_shot/bear.jpg \
  --prompt 'a brown bear in the water with a fish in its mouth' \
  --seed 42 --output /outputs/matrix-shot.mp4
```

[VBench-I2V](../../../../evaluation/vbench_i2v/README.md) uses the original
15 prompts without adding a trigger phrase. The ten-dimension CPU mean
was 0.76591 on C500 and 0.76678 on A100.

```bash
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model remade_matrix_shot
```

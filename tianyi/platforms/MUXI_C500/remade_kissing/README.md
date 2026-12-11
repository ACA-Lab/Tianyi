# Remade Kissing on MetaX C500

Remade Kissing is an image-to-video LoRA for Wan2.1 I2V 14B. The
launcher downloads the original adapter and scaled FP8 base from Hugging
Face. It uses adapter strength 1 and generates 49 frames at 832 × 480 and
16 fps with 30 Euler steps, the simple schedule, CFG 6 and shift 5.
[Adapter](https://huggingface.co/Remade-AI/kissing/tree/32dafdc694b3534b5ff36edb1fb70e95ede3cec6) · [Wan2.1 weights](https://huggingface.co/Comfy-Org/Wan-2.1/tree/123acf1cc74bccbb9bfff8ac1ee72edc08c2341d)

Use the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500),
set `MUXI_RENDER_DEVICE` to your allocated card and place the reference in
`outputs/`. For the adapter effect, include the author's trigger in the prompt.

```bash
tianyi/platforms/MUXI_C500/remade_kissing/run.sh \
  --image /outputs/reference.jpg --prompt 'k144ing kissing, two people lean closer' \
  --seed 42 --output /outputs/kissing.mp4
```

The [VBench-I2V evaluation](../../../../evaluation/vbench_i2v/)
uses fifteen fixed source images and their original captions. These captions
measure general image-to-video quality with the adapter loaded.

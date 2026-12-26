# Remade Kissing on MetaX C500

Remade Kissing is an image-to-video LoRA for Wan2.1 I2V 14B. The
launcher downloads the original adapter and scaled FP8 base from Hugging
Face. It uses adapter strength 1 and generates 49 frames at 832 × 480 and
16 fps with 30 Euler steps, the simple schedule, CFG 6 and shift 5.
[Adapter](https://huggingface.co/Remade-AI/kissing/tree/32dafdc694b3534b5ff36edb1fb70e95ede3cec6) · [Wan2.1 weights](https://huggingface.co/Comfy-Org/Wan-2.1/tree/123acf1cc74bccbb9bfff8ac1ee72edc08c2341d)

Use the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to your allocated card. For the adapter effect, include the author's trigger in the prompt.

Example input · [bear.jpg](../../../models/remade_kissing/bear.jpg)

```bash
tianyi/platforms/MUXI_C500/remade_kissing/run.sh \
  --image /workspace/tianyi/models/remade_kissing/bear.jpg \
  --prompt 'a brown bear in the water with a fish in its mouth' \
  --seed 42 --output /outputs/kissing.mp4
```

## Evaluation

The [VBench-I2V evaluation](../../../../evaluation/vbench_i2v/) generates 15 clips
with the adapter enabled and seeds 42–56.

The benchmark keeps the original captions without the LoRA trigger.

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model remade_kissing
```

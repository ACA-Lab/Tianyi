# LTX-2.3 ICEdit Insight

Example inputs · [road.jpg](road.jpg) · [compressed-road.mp4](compressed-road.mp4)

```sh
tianyi/models/ltx23_iced_insight/run.sh --video /workspace/tianyi/models/ltx23_iced_insight/compressed-road.mp4 --prompt "Remove compression artifacts and restore fine detail." --output /outputs/restored.mp4
```

To restore a still image, replace `--video /workspace/tianyi/models/ltx23_iced_insight/compressed-road.mp4` with `--image /workspace/tianyi/models/ltx23_iced_insight/road.jpg`. The runner repeats the image for 17 frames.

## Evaluation

```sh
python3 -m evaluation.vbench_i2v.evaluate --model ltx23_iced_insight --expected-frames 17
```

The A100 run used the native single-stage restoration pipeline with the restoration LoRA at strength 1.0. It generated 17 frames at 320 × 512 and 24 fps with the five-step workflow sigma schedule. [Author pipeline](https://github.com/joyfoxai/LTX2-ICEdit-Insight/tree/e54392f735fa7f3e8640fb6fe70bc08c5f5dcf5d) · [Checkpoint and LoRA](https://huggingface.co/joyfox/LTX2.3-ICEdit-Insight/tree/4e81eeb7b3d5addf773668b7c3911f0a30ee891d)

Run `M000966-i2v-04` scored **0.713649317977631** across ten VBench I2V dimensions. The evaluation encodes each of the 15 frozen condition images as a 17-frame lossless control video and preserves each prompt and seed. [VBench I2V protocol](../../../evaluation/vbench_i2v/README.md)

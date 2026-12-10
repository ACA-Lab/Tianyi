# StoryMem

Example input · [bear.jpg](bear.jpg)

```sh
tianyi/models/storymem/run.sh --image /workspace/tianyi/models/storymem/bear.jpg --prompt "a bear catches a fish" --output /outputs/storymem.mp4
python3 -m evaluation.vbench_i2v.evaluate --model storymem --expected-frames 17
```

The A100 run uses three FSDP ranks, both rank-128 StoryMem adapters on Wan2.2 I2V A14B, and eight UniPC steps. It generates 17 frames at 16 fps with a maximum area of 480 × 320 pixels.

Run `M001009-storymem-memoryproxy15-20261201` scored **0.7687255904512751**. Each of the 15 frozen VBench I2V images serves as a memory reference for an independent single shot. The score averages ten VBench I2V dimensions and measures single-shot quality. [Checkpoint](https://huggingface.co/Kevin-thu/StoryMem/tree/6dc32f376da3a4552b871ae85b03221ba50dd1f6) · [VBench I2V protocol](../../../evaluation/vbench_i2v/README.md)

StoryMem source is distributed under the [S-Lab License 1.0](https://github.com/Kevin-thu/StoryMem/blob/052c68d2627a22a95f79dbb4d3376cc30c96f1a3/LICENSE.md).

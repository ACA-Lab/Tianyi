# LingBot World Base Cam on MetaX C500

[LingBot World Base Cam](https://huggingface.co/robbyant/lingbot-world-base-cam)
animates a still image from a text prompt. The runner downloads the published
checkpoint and uses the [A100 entry point](../../../models/lingbot_world_base_cam/infer.py)
with FSDP and Ulysses sequence parallelism across two C500 cards.

## Inference

Build the [shared C500 image](../whitebox_cartoonizer/README.md#inference).
Set `MUXI_RENDER_DEVICES` to the two assigned render nodes separated by a comma.

Example input · [source.jpg](../../../models/lingbot_world_base_cam/source.jpg)

```sh
bash tianyi/platforms/MUXI_C500/lingbot_world_base_cam/run.sh \
  --image /workspace/tianyi/models/lingbot_world_base_cam/source.jpg \
  --prompt 'A brown bear in the water with a fish in its mouth.' \
  --seed 42 --output /outputs/lingbot.mp4
```

## Evaluation

[VBench I2V](../../../../evaluation/vbench_i2v/README.md) uses 15 square
images with seeds 42–56. The runner generates 161 frames at 624 × 624 and
16 fps without a camera trajectory. It uses 70 UniPC steps, shift 10 and
guidance 5 for both noise ranges.

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model lingbot_world_base_cam
```

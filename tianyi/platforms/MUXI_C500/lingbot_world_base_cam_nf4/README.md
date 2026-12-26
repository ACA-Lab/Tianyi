# LingBot World Base Cam NF4 on MetaX C500

LingBot World generates a video from a reference image and a prompt. It swaps two NF4 experts on one card and runs the T5 encoder on CPU. The C500 implementation decodes the packed weights to BF16 and matches A100 rounding for the initial noise and timestep projections.

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to your card's render node. Follow the [one-time table export](../pyramid_flow_sd3/README.md#inference) to put `a100-trig.npz` in `outputs/`. The first run downloads the [publisher's code and checkpoints](https://huggingface.co/cahlen/lingbot-world-base-cam-nf4/tree/12a8e992005c076c14e2387d5ae9bb4cf25c05d5).

Example input · [bear.jpg](../../../models/lingbot_world_base_cam_nf4/bear.jpg)

```sh
export TIANYI_ASSET_DIR="$PWD/outputs"
bash tianyi/platforms/MUXI_C500/lingbot_world_base_cam_nf4/run.sh \
  --image /workspace/tianyi/models/lingbot_world_base_cam_nf4/bear.jpg \
  --prompt 'A bear stands in shallow water' \
  --seed 42 --output /outputs/bear.mp4
```

The sampler uses 40 UniPC steps with guidance 5 and shift 5. It preserves the source aspect ratio within a 480 × 832 pixel budget and produces 81 frames at 16 fps. The camera trajectory is omitted.

## Evaluation

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model lingbot_world_base_cam_nf4
```

The [VBench-I2V evaluation](../../../../evaluation/vbench_i2v/README.md) scored **0.86178** on C500 and **0.88364** on A100 across 15 clips.

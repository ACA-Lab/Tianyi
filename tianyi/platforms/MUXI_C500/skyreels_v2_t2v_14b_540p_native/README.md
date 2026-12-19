# SkyReels V2 T2V 14B 540P on MetaX C500

SkyReels V2 generates a 960 × 544 video from a text prompt. It distributes
the BF16 transformer across two cards and offloads idle components to CPU.
Each clip has 97 frames at 24 fps.

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500) and set
`MUXI_RENDER_DEVICES` to two comma-separated render nodes on the same host.
Follow the [Pyramid-Flow instructions](../pyramid_flow_sd3/README.md#inference)
to put the shared A100 rounding table in `outputs/a100-trig.npz`. Both cards
use it to generate the initial noise from the supplied seed.

The launcher downloads the [published weights](https://huggingface.co/Skywork/SkyReels-V2-T2V-14B-540P/tree/7031b32f2537572c1da0ce4de2b36ca69cb489f0)
and uses the [A100 configuration](../../../models/skyreels_v2_t2v_14b_540p_native/config.json)
with 50 steps, guidance 6 and shift 8.

```sh
bash tianyi/platforms/MUXI_C500/skyreels_v2_t2v_14b_540p_native/run.sh \
  --prompt 'a person swimming in ocean' --seed 42 --output /outputs/swimmer.mp4
```

## Evaluation

[VBench](../../../../evaluation/vbench_t2v/README.md) scores 15 clips on CPU
and reports the mean of 16 dimension scores.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model skyreels_v2_t2v_14b_540p_native
```

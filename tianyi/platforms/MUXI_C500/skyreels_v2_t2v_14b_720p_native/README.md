# SkyReels V2 T2V 14B 720P on MetaX C500

SkyReels turns a text prompt into a 1280 × 720 video. The native pipeline
splits each sequence across two cards and moves idle transformer blocks
to CPU. Each clip contains 121 frames at 24 fps.

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500) and set
`MUXI_RENDER_DEVICES` to two comma-separated render nodes on the same host.
The first run downloads the [published weights](https://huggingface.co/Skywork/SkyReels-V2-T2V-14B-720P/tree/57bc84a2172b60f4307d8560b10b7f811f8bcaff).

```sh
bash tianyi/platforms/MUXI_C500/skyreels_v2_t2v_14b_720p_native/run.sh \
  --prompt 'a person swimming in ocean' --seed 42 --output /outputs/swimmer.mp4
```

The [sampling configuration](../../../models/skyreels_v2_t2v_14b_720p_native/config.json)
uses 50 steps, guidance 6 and shift 8. The transformer runs in BF16 and
the VAE in FP32. Each group of 512 queries attends to all keys and values.

## Evaluation

[VBench](../../../../evaluation/vbench_t2v/README.md) scores 15 clips on CPU.
The C500 mean over 16 dimensions was **0.688938**.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model skyreels_v2_t2v_14b_720p_native
```

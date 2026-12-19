# SkyReels V2 DF 14B 720P on MetaX C500

SkyReels V2 uses diffusion forcing to generate a video from a text prompt.
The 14B model shares each sequence across four cards and offloads idle
components to CPU. It uses 57-frame windows with a 17-frame overlap.

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500) and set
`MUXI_RENDER_DEVICES` to four comma-separated render nodes on one host.
The first run downloads the [published weights](https://huggingface.co/Skywork/SkyReels-V2-DF-14B-720P/tree/21bae7ad4dd1335500988ce7ad56d6c532fc8a44).

```sh
bash tianyi/platforms/MUXI_C500/skyreels_v2_df_14b_720p_native/run.sh \
  --prompt 'A person swimming in the ocean.' \
  --seed 42 --output /outputs/swimmer.mp4
```

The [sampling configuration](../../../models/skyreels_v2_df_14b_720p_native/config.json)
uses 30 steps, guidance 6 and shift 8. Each video contains 121 frames
at 1280 × 720 and 24 fps. Long noncausal attention blocks
process up to 512 queries at a time against all keys and values.

## Evaluation

[VBench](../../../../evaluation/vbench_t2v/README.md) scores 15 videos on CPU
and reports the mean of 16 dimension scores.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model skyreels_v2_df_14b_720p_native
```

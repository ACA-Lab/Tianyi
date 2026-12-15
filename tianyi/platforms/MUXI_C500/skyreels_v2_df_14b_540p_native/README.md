# SkyReels V2 DF 14B 540P on MetaX C500

SkyReels generates a video from a text prompt. The 14B model splits the video
sequence across four cards and offloads idle components to CPU.

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500) and set
`MUXI_RENDER_DEVICES` to four comma-separated render nodes on one host.
The first run downloads the [published weights](https://huggingface.co/Skywork/SkyReels-V2-DF-14B-540P/tree/46ed789be08760a3e68d96bc78ddfd8c70be4eee).

```sh
bash tianyi/platforms/MUXI_C500/skyreels_v2_df_14b_540p_native/run.sh \
  --prompt 'A person swimming in the ocean.' \
  --seed 42 --output /outputs/swimmer.mp4
```

The [sampling configuration](../../../models/skyreels_v2_df_14b_540p_native/config.json)
uses 30 steps, guidance 6 and shift 8. Each video contains 97 frames
at 960 × 544 and 24 fps. Long noncausal attention blocks
process up to 2,048 queries at a time against all keys and values.

## Evaluation

[VBench](../../../../evaluation/vbench_t2v/README.md) scores 15 videos on CPU
and reports the mean of 16 dimension scores.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model skyreels_v2_df_14b_540p_native
```

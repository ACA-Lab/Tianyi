# SkyReels V2 DF 1.3B 540P on MetaX C500

SkyReels generates a video from a text prompt. The 1.3B model extends a
97-frame window to 129 frames with a 17-frame overlap. TeaCache uses a
threshold of 0.3 with retention steps enabled.

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500) and set
`MUXI_RENDER_DEVICE` to one allocated render node.
The first run downloads the [published weights](https://huggingface.co/Skywork/SkyReels-V2-DF-1.3B-540P/tree/1100111771ba2d921f10e76991f54db9f73edb3d).

```sh
bash tianyi/platforms/MUXI_C500/skyreels_v2_df_1_3b_540p_native/run.sh \
  --prompt 'A person swimming in the ocean.' \
  --seed 42 --output /outputs/swimmer.mp4
```

The [sampling configuration](../../../models/skyreels_v2_df_1_3b_540p_native/config.json)
uses 30 steps, guidance 6 and shift 8. Each video contains 129 frames
at 960 × 544 and 24 fps. The seed controls the
initial noise. SkyReels draws additional history noise from the global
generator, so repeated runs can differ.

## Evaluation

[VBench](../../../../evaluation/vbench_t2v/README.md) scores 15 videos on CPU
and reports the mean of 16 dimension scores.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model skyreels_v2_df_1_3b_540p_native
```

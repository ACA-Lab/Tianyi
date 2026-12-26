# LTX-Video 0.9.1 on MetaX C500

LTX-Video turns a text prompt into a 161-frame clip. C500 and A100 use the same BF16 weights, CPU seed and sampling settings. Both generate 704 × 480 video in 50 steps with guidance 3 and frame-rate conditioning at 25 fps. The H.264 output plays at 24 fps. The first run downloads the pinned checkpoint. [Checkpoint](https://huggingface.co/a-r-r-o-w/LTX-Video-0.9.1-diffusers/tree/d1f5a9f462ff42bb3d5b0a4468c058ea4acd27bb)

## Inference

Build the shared image and set `MUXI_RENDER_DEVICE` to the allocated card's render node. [C500 setup](../whitebox_cartoonizer/README.md)

```sh
bash tianyi/platforms/MUXI_C500/ltx_video_0_9_1/run.sh \
  --prompt "a person swimming in ocean" --seed 42 --output /outputs/swimmer.mp4
```

## Evaluation

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model ltx_video_0_9_1
```

The evaluation uses one clip per prompt for the same 15 VBench prompts and averages 16 dimensions. Under the same encoder settings and scoring protocol, C500 scored **0.589568** and A100 scored **0.592155**. [VBench dataset and protocol](../../../../evaluation/vbench_t2v/README.md)

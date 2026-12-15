# Pyramid-Flow MiniFlux on MetaX C500

[Pyramid-Flow](https://github.com/jy0205/Pyramid-Flow) generates a video from
a text prompt at progressively higher resolutions. The 384p MiniFlux model
produces 121 frames at 640 × 384 and 24 fps.

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500) and set
`MUXI_RENDER_DEVICE` to the assigned render node. The first run downloads the
[MiniFlux weights](https://huggingface.co/rain1011/pyramid-flow-miniflux/tree/c0ea661ae8fc64ddf57e2caa4717daea085dca91)
from Hugging Face.

```sh
bash tianyi/platforms/MUXI_C500/pyramid_flow_miniflux/run.sh \
  --prompt "A person swimming in the ocean" --seed 42 --output /outputs/swimmer.mp4
```

The BF16 pipeline uses 20 steps per stage and guidance 7 for the first frame,
then 10 steps per stage and guidance 5. C500 computes masked attention in FP32
in blocks of 512 queries for the remaining frames.

## Evaluation

[VBench](../../../../evaluation/vbench_t2v/README.md) scores 15 videos on the
CPU. The mean across 16 dimensions was **0.734740** on C500 and **0.746644** on A100.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model pyramid_flow_miniflux
```

# Pyramid-Flow MiniFlux on MLU590

Pyramid-Flow MiniFlux generates 640 × 384 video using a three-stage flow
matching sampler. Its preset emits 121 frames at 24 fps. The first image
uses 20 steps per scale and the subsequent video units use 10. The launcher
downloads the pinned MiniFlux weights and uses BF16 on one MLU590.
[Weights](https://huggingface.co/rain1011/pyramid-flow-miniflux/tree/c0ea661ae8fc64ddf57e2caa4717daea085dca91)

```sh
bash tianyi/platforms/MLU_590/pyramid_flow_miniflux/run.sh \
    --prompt 'A person swimming in the ocean.' --seed 42 --output /outputs/swimming.mp4
```

The VBench command renders the same 15 prompts as A100 and reports the
macro mean of the 16 dimensions.

```sh
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model pyramid_flow_miniflux
```

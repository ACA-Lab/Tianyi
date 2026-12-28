# Pyramid-Flow MiniFlux on Ascend 910B

The runner downloads [MiniFlux](https://huggingface.co/rain1011/pyramid-flow-miniflux) and generates 121 frames at 640×384 and 24 fps. The [Pyramid-Flow pipeline](https://github.com/jy0205/Pyramid-Flow) takes 20 steps per stage for the first latent frame and 10 for each subsequent one.

```sh
tianyi/platforms/Ascend_910B/pyramid_flow_miniflux/run.sh --prompt "a person swimming in ocean" --seed 42 --output /outputs/miniflux.mp4
python3 -m evaluation.vbench_t2v.evaluate_ascend910b --model pyramid_flow_miniflux --expected-frames 121
```

On the 15 [VBench](https://github.com/Vchitect/VBench) prompts, the mean across 16 dimensions was **0.737932** (A100 **0.746644**).

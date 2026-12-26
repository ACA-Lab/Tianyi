# LTX-2 DeepZoom on MetaX C500

DeepZoom is a style adapter for video generation with the LTX-2 19B FP8
development checkpoint. The shared A100 workflow applies DeepZoom at
strength 1 and the distilled adapter at 0.5. It uses eight Euler ancestral
CFG++ steps, CFG 4 and the recorded sigma sequence to generate 65 frames
at 576 × 320 and 24 fps.
[Adapter weights](https://huggingface.co/oumoumad/deepzoom-lora/tree/b4e8459bbb4c9047e95d50c0aa7303fb2e6d2345) ·
[Base model](https://huggingface.co/Lightricks/LTX-2/tree/64f65d09e0b76c96202b5bc09997673184cf9b5d)

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500)
and set `MUXI_RENDER_DEVICE` to the assigned card's render node.

```sh
tianyi/platforms/MUXI_C500/ltx2_deepzoom/run.sh \
  --prompt 'DEEPZOOM into a drop of water on a leaf' \
  --seed 42 --output /outputs/deepzoom.mp4
```

[VBench T2V](../../../../evaluation/vbench_t2v/README.md) scores the same
15 unmodified prompts and seeds 42–56 as on A100. The paired CPU scorer
gave C500 0.60696 and A100 0.61624 across the 16 dimensions.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model ltx2_deepzoom
```

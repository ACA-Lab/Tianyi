# InfiniteZoom Mochi on MetaX C500

InfiniteZoom Mochi applies a rank-16 LoRA to Genmo's Mochi video model. The
A100 and C500 launchers share BF16 sampling, 64 steps on the linear-quadratic
schedule, guidance 6, and tiled spatial decoding. The sampler produces
37 frames at 848 × 480 and the MoviePy writer encodes 38 frames at 30 fps.
[LoRA](https://huggingface.co/martintomov/InfiniteZoom-Mochi/tree/322e30915794f9f8069eaf1aecec53a987516750)
· [Base weights mirror](https://huggingface.co/caralhox/mochi-1-preview/tree/f50b176ce31ca8b0fc4f2a8281a2842d8d5cb38c)

Build the shared C500 image from the repository root. The launcher downloads
the pinned base weights, text encoder and adapter.

```sh
docker build -f dockerfiles/Dockerfile_MUXIC500 -t tianyi:muxic500 dockerfiles
export MUXI_RENDER_DEVICE=/dev/dri/renderD128
bash tianyi/platforms/MUXI_C500/infinite_zoom_mochi/run.sh \
  --prompt 'a person swimming in ocean' --seed 42 --output /outputs/infinite-zoom.mp4
```

Evaluate the same 15 prompts and seeds as A100. The evaluator checks the
38 decoded frames and scores the 16 VBench dimensions on CPU.
[VBench setup](../../../../evaluation/vbench_t2v/README.md)

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model infinite_zoom_mochi
```

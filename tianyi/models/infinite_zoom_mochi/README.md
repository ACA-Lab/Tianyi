# InfiniteZoom Mochi

The native Genmo transformer applies the rank-16 InfiniteZoom LoRA. It uses BF16, SDPA, CPU offload and tiled spatial decoding on one A100. The sampler runs 64 steps with a linear-quadratic noise schedule and guidance 6. [Adapter](https://huggingface.co/martintomov/InfiniteZoom-Mochi/tree/322e30915794f9f8069eaf1aecec53a987516750) · [Native DiT and decoder](https://huggingface.co/genmo/mochi-1-preview/tree/14be5fcea23095ed330cb214647916a451e38b6e) · [Genmo implementation](https://github.com/genmoai/mochi/tree/0c86aebf386e6622deadfb47ff1996878cefc0ac)

```sh
bash tianyi/models/infinite_zoom_mochi/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/infinite-zoom.mp4
```

The sampler produced 37 frames at 848 × 480 for each of the 15 prompts. MoviePy encoded each clip as 38 frames at 30 fps. The mean across the 16 VBench dimensions on those files was **0.721542**. [Evaluation and prompts](../../../evaluation/vbench_t2v/README.md)

```sh
python3 evaluation/vbench_t2v/evaluate.py --model infinite_zoom_mochi
```

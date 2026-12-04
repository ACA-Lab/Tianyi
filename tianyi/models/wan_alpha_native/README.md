# Wan-Alpha

```sh
tianyi/models/wan_alpha_native/run.sh --prompt 'Colorful bubbles float through the air.' \
  --seed 42 --output /outputs/bubbles.mp4
```

The first run downloads the [model](https://huggingface.co/htdong/Wan-Alpha) and caches the Wan2.1 DiT merged with DoRA and LightX2V on CPU. Four A100 GPUs generate 49 frames at 848 × 480 and 16 fps. The ZIP contains the RGBA frames, and the MP4 composites them over neutral gray.

```sh
python3 evaluation/vbench_t2v/evaluate.py --model wan_alpha_native
```

VBench scores the RGB preview. The archived mean across 16 dimensions and 15 prompts was **0.618756**. [Evaluation](../../../evaluation/vbench_t2v/README.md)

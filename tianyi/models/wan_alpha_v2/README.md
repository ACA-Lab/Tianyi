# Wan-Alpha v2

```sh
tianyi/models/wan_alpha_v2/run.sh --prompt 'Colorful bubbles float through the air.' \
  --seed 42 --output /outputs/bubbles.mp4
```

The [model](https://huggingface.co/htdong/Wan-Alpha-v2.0) uses a Gaussian mask to offset the initial noise. Four A100 GPUs generate 49 frames at 848 × 480 and 16 fps. The ZIP contains the RGBA frames, and the MP4 composites them over neutral gray.

```sh
python3 evaluation/vbench_t2v/evaluate.py --model wan_alpha_v2
```

VBench scores the RGB preview. The archived mean across 16 dimensions and 15 prompts was **0.705577**. [Evaluation](../../../evaluation/vbench_t2v/README.md)

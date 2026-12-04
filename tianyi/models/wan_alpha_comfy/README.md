# Wan-Alpha ComfyUI

```sh
tianyi/models/wan_alpha_comfy/run.sh --prompt 'Colorful bubbles float through the air.' \
  --seed 42 --output /outputs/bubbles.mp4
```

The A100 workflow generates 33 frames at 832 × 480 and 16 fps with four UniPC steps. The MP4 shows the animation on a checkerboard, and the adjoining ZIP contains the RGBA frames. [Model](https://huggingface.co/htdong/Wan-Alpha_ComfyUI)

```sh
python3 evaluation/vbench_t2v/evaluate.py --model wan_alpha_comfy
```

VBench scores the checkerboard preview. The archived 15-prompt mean across 16 dimensions was **0.618896**. [Evaluation](../../../evaluation/vbench_t2v/README.md)

# CineScale 1.3B

CineScale applies a LoRA and NTK scaling to Wan 2.1 1.3B for high-resolution text-to-video generation. The C500 and A100 runs use BF16, NTK scaling `[1, 20, 20]`, 50 steps, guidance 5.0 and sigma shift 7.0. Each clip has 17 frames at 1920 × 1088 and 15 fps. [Author source](https://github.com/Eyeline-Labs/CineScale/tree/01d0dcb91c6acc300714878f3d02d3d3cc83485b) · [CineScale weights](https://huggingface.co/Eyeline-Labs/CineScale/tree/a23c31a77922c98c2266374a72252481400b67b6) · [Wan base](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B/tree/37ec512624d61f7aa208f7ea8140a131f93afc9a)

Build the shared C500 image and select the assigned render node. The launcher downloads the pinned base and LoRA. [C500 setup](../whitebox_cartoonizer/README.md)

```bash
bash tianyi/platforms/MUXI_C500/cinescale_1_3b/run.sh \
  --prompt 'a person swimming in ocean' --seed 42 --output /outputs/cinescale.mp4
```

The evaluator generates one clip per prompt for the 15 frozen VBench prompts, with seeds 42 through 56. It uses all 16 dimensions and scores on CPU. The accepted C500 macro mean was **0.632396** for this 17-frame subset. [Evaluation protocol](../../../../evaluation/vbench_t2v/README.md)

```bash
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model cinescale_1_3b
```

# LingBot 30B-A3B Q3_K_M

The shared CUDA 12.4 image runs RealRebelAI's ComfyUI MoE loader on one A100. The launcher downloads the Q3_K_M transformer and the companion LingBot 1.3B encoder and VAE. It inserts the input prompt verbatim into the author's structured caption and renders 21 frames at 832 × 480, 24 fps and 20 steps. [GGUF weights](https://huggingface.co/realrebelai/LingBot-30B-3B_GGUF_ComfyUI/tree/9eabbc3603f6e1f2548f6dc9fa3a714124338f7a) · [Author nodes](https://github.com/RealRebelAI/ComfyUI_Rebels_LingBot/tree/731856c050fb097101030cf467b59f11d43ca015)

```bash
bash tianyi/models/lingbot_30b_a3b_gguf/run.sh \
  --prompt 'A quiet street at dusk' --output /outputs/lingbot-30b.mp4
python3 -m evaluation.vbench_t2v.evaluate --model lingbot_30b_a3b_gguf
```

The archived run scored **0.553115** across 16 VBench T2V dimensions on the frozen 15-prompt subset. Each dimension uses one or two clips. Color scored zero because the detector found no target in that dimension's clip. [Evaluation protocol](../../../evaluation/vbench_t2v/README.md)

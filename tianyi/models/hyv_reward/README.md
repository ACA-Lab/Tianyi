# HYVReward

HYVReward provides separate HPS and MPS LoRAs for HunyuanVideo. The runner uses the official FP8 base and scale map on one A100 with CPU offload. It applies the scale map to the targeted linear weights before fusing the LoRA in BF16. [Adapters](https://huggingface.co/hashu786/HYVReward/tree/371082934410a76da6248b9dc8c5179ad3b10735) · [Base weights](https://huggingface.co/tencent/HunyuanVideo/tree/6204ad6aea1a77ff5aba337c88278bb9500eb37d)

```bash
GPU_ID=0 tianyi/models/hyv_reward/run.sh --variant HPS \
  --prompt "A person swimming in the ocean" --seed 42 --output /outputs/hps.mp4
```

```bash
GPU_ID=0 python3 evaluation/vbench_t2v/evaluate.py --model hyv_reward
```

Each branch uses the same 15 VBench prompts and seeds 42–56, with 65 frames per clip at 832 × 480 and 24 fps. The archived 16-dimension macro means were **0.737005** for HPS and **0.728633** for MPS. Each branch has its own metrics file. [VBench protocol](../../../evaluation/vbench_t2v/)

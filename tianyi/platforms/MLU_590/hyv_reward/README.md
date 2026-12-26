# HYVReward HPS on MLU590

[HYVReward HPS](https://huggingface.co/hashu786/HYVReward/tree/371082934410a76da6248b9dc8c5179ad3b10735) is a rank-128 LoRA for [HunyuanVideo](https://huggingface.co/tencent/HunyuanVideo/tree/6204ad6aea1a77ff5aba337c88278bb9500eb37d). The MLU runner uses the epoch 40 HPS adapter. The shared loader downloads the FP8 checkpoint, scale map, VAE and adapter from Hugging Face. It gets the Llama encoder from Hugging Face and CLIP from ModelScope. [Pinned revisions](../../../models/hyv_reward/config.json)

## Inference

The runner uses the scale map to convert the 240 LoRA target layers to BF16 before fusion. The other 80 FP8 layers keep their original weights. The MLU runs 35 reverse Euler steps with flow shift 7 and embedded guidance 6. Each clip has 65 frames at 832 × 480 and 24 fps.

```sh
bash tianyi/platforms/MLU_590/hyv_reward/run.sh \
  --prompt 'a person swimming in ocean' --seed 42 \
  --output /outputs/hyv_reward/sample.mp4
```

## Evaluation

[VBench T2V](../../../../evaluation/vbench_t2v/README.md) uses 15 fixed prompts and seeds 42–56. The archived HPS mean across 16 dimensions was **0.701932** on MLU590 and **0.737005** on A100. The official scene judge runs its Swin input projection on CPU. AMT also uses CPU for border sampling.

```sh
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model hyv_reward
```

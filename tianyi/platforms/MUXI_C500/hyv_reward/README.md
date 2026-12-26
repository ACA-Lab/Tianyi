# HYVReward on MetaX C500

HYVReward provides two reward-tuned LoRAs for HunyuanVideo, HPS and MPS.
The shared A100 runner applies the official FP8 scale map and fuses each
adapter into its target layers in BF16. It generates 65 frames at
832 × 480 and 24 fps with 35 flow steps, CFG 1, embedded guidance 6 and
flow shift 7.
[Adapters](https://huggingface.co/hashu786/HYVReward/tree/371082934410a76da6248b9dc8c5179ad3b10735) ·
[HunyuanVideo weights](https://huggingface.co/tencent/HunyuanVideo/tree/6204ad6aea1a77ff5aba337c88278bb9500eb37d)

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500)
and set `MUXI_RENDER_DEVICE` to the assigned card's render node. Accept
the Hugging Face terms for the shared text encoder checkpoint and sign
in before the first run.

```sh
tianyi/platforms/MUXI_C500/hyv_reward/run.sh --variant HPS \
  --prompt 'a person swimming in ocean' --seed 42 --output /outputs/hyv_reward.mp4
```

[VBench T2V](../../../../evaluation/vbench_t2v/README.md) evaluates HPS and
MPS separately with the same 15 prompts and seeds 42–56 as on A100. The
CPU scorer checks all 65 frames and reports a 16-dimension mean for each
adapter. HPS scored 0.70254 on C500 and 0.73697 on A100. MPS scored
0.70389 on C500 and 0.72858 on A100.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model hyv_reward
```

# Wan2.1-Fun-Reward-LoRAs

The scored checkpoint uses the 1.3B InP base and the HPS2.1 adapter at weight 0.55. The run used BF16, full GPU placement, TeaCache and 20 flow-matching steps with guidance scale 6. Each prompt generates 17 frames at 576 × 320 and 8 fps. [Base model](https://huggingface.co/alibaba-pai/Wan2.1-Fun-1.3B-InP/tree/9bcbbcf673c0e6a996df6f3f25bee596ffa36d47) [Model release](https://huggingface.co/alibaba-pai/Wan2.1-Fun-Reward-LoRAs/tree/7b22a5e497f239c40cc1e12a76e54f3a1b930ee5) · [VideoX-Fun source](https://github.com/aigc-apps/VideoX-Fun/tree/67e3b4b8184ae8ff61ab3e3fbdb68bb817f41515)

```sh
bash tianyi/models/wan21_fun_reward_loras/run.sh --prompt 'a car driving down a road' --seed 42 --output /outputs/sample.mp4
```

The A100 run used for the December 15 evaluation (M000088-t2v-18) rounds
RGB values to the nearest integer after scaling by 255. It encodes the
17 frames with libx264 at quality 8 and 8 fps. The recorded mean across 16 VBench
dimensions was **0.645131** on one A100. The rerun reproduced all 15 MP4
files byte for byte and scored **0.645140** with the repository evaluator. [Evaluation protocol](../../../evaluation/vbench_t2v/README.md)

```sh
python3 evaluation/vbench_t2v/evaluate.py --model wan21_fun_reward_loras
```

# Wan2.2-Fun A14B InP with HPS2.1 Reward LoRAs

Generate 81 frames at 832 × 480 and 16 fps on a single A100. The archived HPS2.1 route applies separate high-noise and low-noise LoRAs at scale 0.5 to the original A14B InP checkpoint. The author’s empty image and mask helper prepares the text-only condition. [Model release](https://huggingface.co/alibaba-pai/Wan2.2-Fun-A14B-InP/tree/2d27b954ae261511085d2c98365729b15d2a235a) · [Reward LoRAs](https://huggingface.co/alibaba-pai/Wan2.2-Fun-Reward-LoRAs/tree/98ccd8617f3101dc7ca388510dd7e65f5f42d91c) · [VideoX-Fun source](https://github.com/aigc-apps/VideoX-Fun/tree/67e3b4b8184ae8ff61ab3e3fbdb68bb817f41515)

The archived run uses BF16, 50 flow-matching steps, guidance scale 6, TeaCache and model CPU offload. [Inference settings](config.json)

```sh
bash tianyi/models/wan22_fun_a14b_reward_loras/run.sh --prompt 'a brown bear in the water' --seed 42 --output /outputs/wan22_fun_a14b_reward_loras/sample.mp4
```

All 15 archived text-to-video clips decoded successfully. The mean across the 16 VBench dimensions was **0.682917**. Run the full protocol from the repository root. [Evaluation protocol](../../../evaluation/vbench_t2v/README.md)

```sh
python3 evaluation/vbench_t2v/evaluate.py --model wan22_fun_a14b_reward_loras
```

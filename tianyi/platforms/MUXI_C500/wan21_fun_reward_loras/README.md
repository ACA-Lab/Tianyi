# Wan2.1 Fun Reward LoRAs on MetaX C500

This text-to-video model combines the [Wan2.1 Fun 1.3B InP checkpoint](https://huggingface.co/alibaba-pai/Wan2.1-Fun-1.3B-InP) and the [HPS2.1 reward LoRA](https://huggingface.co/alibaba-pai/Wan2.1-Fun-Reward-LoRAs) at weight 0.55. Both platforms use the [same BF16 pipeline](../../../models/wan21_fun_reward_loras/config.json) with TeaCache, 20 flow-matching steps, guidance 6 and shift 3.

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the allocated render node. The runner downloads both checkpoints on first use and generates 17 frames at 576 × 320 and 8 fps.

```sh
bash tianyi/platforms/MUXI_C500/wan21_fun_reward_loras/run.sh \
  --prompt "A car driving down a country road" --seed 42 --output /outputs/car.mp4
```

## Evaluation

[VBench T2V](../../../../evaluation/vbench_t2v/README.md) runs 15 prompts with device seeds 42–56. The CPU evaluator averages all 16 dimension scores.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model wan21_fun_reward_loras
```

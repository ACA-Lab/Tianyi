# CogVideoX-Fun V1.1 Reward LoRAs on Ascend 910B

Choose `2b_HPS`, `2b_MPS`, `5b_HPS` or `5b_MPS`. The script merges the [reward LoRA](https://huggingface.co/alibaba-pai/CogVideoX-Fun-V1.1-Reward-LoRAs) at strength 0.7 into the [2B](https://huggingface.co/alibaba-pai/CogVideoX-Fun-V1.1-2b-InP) or [5B](https://huggingface.co/alibaba-pai/CogVideoX-Fun-V1.1-5b-InP) base.

```bash
bash tianyi/platforms/Ascend_910B/cogvideox_fun_v11_reward_loras/run.sh --variant 2b_HPS --prompt 'a person swimming in ocean' --seed 42 --output /outputs/swimmer.mp4
```

[VBench](../../../../evaluation/vbench_t2v/) runs the same 15 prompts for each adapter. The four scores averaged **0.661489**. See `vbench_metrics.json` for the breakdown.

```bash
python3 -m evaluation.vbench_t2v.evaluate_ascend910b --model cogvideox_fun_v11_reward_loras
```

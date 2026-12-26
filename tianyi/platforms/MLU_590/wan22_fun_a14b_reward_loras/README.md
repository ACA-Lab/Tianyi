# Wan2.2-Fun A14B Reward LoRAs on MLU590

[Wan2.2-Fun Reward LoRAs](https://huggingface.co/alibaba-pai/Wan2.2-Fun-Reward-LoRAs) adapt the high-noise and low-noise experts of [Wan2.2-Fun-A14B-InP](https://huggingface.co/alibaba-pai/Wan2.2-Fun-A14B-InP). This text-to-video run applies both HPS2.1 LoRAs at scale 0.5. The launcher downloads the revisions pinned in the [A100 configuration](../../../models/wan22_fun_a14b_reward_loras/config.json).

## Inference

One MLU590 generates 81 frames at 832 × 480 and 16 fps. Both platforms use BF16, 50 FlowMatch Euler steps, guidance 6, shift 5 and TeaCache. VideoX-Fun writes the MP4 with the author's default H.264 settings (CRF 23).

```sh
bash tianyi/platforms/MLU_590/wan22_fun_a14b_reward_loras/run.sh --prompt 'A brown bear fishing in a stream' --seed 42 --output /outputs/wan22_fun_a14b_reward_loras/bear.mp4
```

## VBench

The runner generates 15 clips with seeds 42–56. Both platforms score all 16 [VBench dimensions](../../../../evaluation/vbench_t2v/README.md) on CPU. The mean was 0.666379 on MLU590 and 0.681466 on A100.

```sh
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model wan22_fun_a14b_reward_loras
```

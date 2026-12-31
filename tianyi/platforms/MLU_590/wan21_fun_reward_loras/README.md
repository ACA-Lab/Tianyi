# Wan2.1-Fun-Reward-LoRAs on MLU590

The [HPS2.1 LoRA](https://huggingface.co/alibaba-pai/Wan2.1-Fun-Reward-LoRAs/tree/7b22a5e497f239c40cc1e12a76e54f3a1b930ee5) adapts the Wan2.1-Fun 1.3B InP model for text-to-video generation. Both platforms use [the same configuration](../../../models/wan21_fun_reward_loras/config.json) with LoRA weight 0.55, 20 steps, guidance 6 and TeaCache threshold 0.10.

## Inference

Prepare the [shared noise tables](../chronoedit_14b/README.md#inference) once. The first run downloads the base model and LoRA from Hugging Face. All four model components stay on one MLU590 in BF16. The CPU computes the initial noise and rotary embeddings.

```sh
bash tianyi/platforms/MLU_590/wan21_fun_reward_loras/run.sh \
    --prompt 'a car driving down a road' --seed 42 --output /outputs/sample.mp4
```

## Evaluation

[VBench](../../../../evaluation/vbench_t2v/README.md) scores 15 clips on the CPU. Each has 17 frames at 576 × 320 and 8 fps. MLU590 uses the VideoX-Fun writer and scores **0.673483**. The [A100 evaluation](../../../models/wan21_fun_reward_loras/README.md) scored **0.645140** in the rerun across the same 16 dimensions.

```sh
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model wan21_fun_reward_loras
```

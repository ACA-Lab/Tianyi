# CogVideoX-Fun V1.1 Reward LoRAs on MLU590

[These adapters](https://huggingface.co/alibaba-pai/CogVideoX-Fun-V1.1-Reward-LoRAs) tune the 2B and 5B CogVideoX-Fun InP models for text-to-video generation using HPS2.1 or MPS rewards. The four variants are `2b_HPS`, `2b_MPS`, `5b_HPS` and `5b_MPS`.

## Inference

The runner downloads the [selected base and LoRA](../../../models/cogvideox_fun_v11_reward_loras/config.json) from Hugging Face. On a fresh installation, run `python3 -m scripts.build_mlu590_sincos` once on an A100 with PyTorch 2.6.0+cu124 and share `$HF_HOME/tianyi/a100-sincos` with the MLU host. This lets the runner reproduce the initial noise for each seed.

```bash
bash tianyi/platforms/MLU_590/cogvideox_fun_v11_reward_loras/run.sh \
    --variant 2b_HPS --prompt 'a person swimming in ocean' \
    --seed 42 --output /outputs/swimmer.mp4
```

Each variant uses LoRA weight 0.7, guidance 7 and 50 DDIM steps. One MLU590 runs the denoiser in BF16 and the VAE in FP32. The output has 49 frames at 512 × 512 and 8 fps.

## Evaluation

```bash
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model cogvideox_fun_v11_reward_loras
```

Each variant runs the same 15 [VBench prompts](../../../../evaluation/vbench_t2v/README.md) with seeds 42–56. The CPU scorer averages 16 dimensions per variant. The final score is the mean of the four variant scores.

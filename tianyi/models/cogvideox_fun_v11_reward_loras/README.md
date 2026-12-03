# CogVideoX-Fun V1.1 Reward LoRAs

Choose the base size and reward adapter with `--variant`. Each combination uses the native CogVideoX-Fun text-only route with its InP base, BF16 denoising, a float32 VAE, a CPU-side adapter merge at strength 0.7, and then model CPU offload. The run generated 49 frames at 512 × 512 and 8 fps, using CogVideoX DDIM, 50 steps and guidance 7. [Reward adapter release](https://huggingface.co/alibaba-pai/CogVideoX-Fun-V1.1-Reward-LoRAs/tree/bf8be496445f7c2112aa5cdadcc0774edc767ec9) · [2B base](https://huggingface.co/alibaba-pai/CogVideoX-Fun-V1.1-2b-InP/tree/78e6e079129207a58ea84a3fde6db15b05c1ffa3) · [5B base](https://huggingface.co/alibaba-pai/CogVideoX-Fun-V1.1-5b-InP/tree/56e4bee327a5466e4dc6fac1c0456e071e29bd5d)

```sh
bash tianyi/models/cogvideox_fun_v11_reward_loras/run.sh --variant 2b_HPS \
  --prompt 'a person swimming in ocean' --seed 42 --output /outputs/sample.mp4
```

Each variant ran all 15 frozen text prompts on one A100 and received an independent 16-dimension VBench score. The reported table value **0.677750** is the four-way arithmetic mean rounded to six decimal places. [VBench protocol](../../../evaluation/vbench_t2v/README.md)

| Variant | Adapter | VBench macro mean |
| --- | --- | ---: |
| `2b_HPS` | 2B HPS2.1 | 0.6423679025865974 |
| `2b_MPS` | 2B MPS | 0.6692382185541502 |
| `5b_HPS` | 5B HPS2.1 | 0.7036037937735427 |
| `5b_MPS` | 5B MPS | 0.695789025187119 |

The evaluation command runs all four variants and writes each result to its own directory. The parent `vbench_metrics.json` contains the individual scores and their mean.

```sh
python3 evaluation/vbench_t2v/evaluate.py --model cogvideox_fun_v11_reward_loras
```

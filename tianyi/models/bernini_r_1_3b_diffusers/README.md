# Bernini-R 1.3B Diffusers

The author’s renderer runs in T2V mode on one A100 with 40 steps, 81 frames at 848 × 480, and 16 fps. The runner downloads the model automatically. [Model](https://huggingface.co/ByteDance/Bernini-R-1.3B-Diffusers) · [Author code](https://github.com/bytedance/Bernini)

```sh
GPU_ID=0 bash tianyi/models/bernini_r_1_3b_diffusers/run.sh --prompt "a person swimming in ocean" --seed 42 --output /outputs/bernini.mp4
```

The archived run generated one video for each of the 15 frozen prompts with seeds 42–56. The equal-weight mean of the 16 VBench dimensions was **0.7061756256911258** using one of the five standard sample slots per prompt. [Generation settings](config.json) · [Evaluation](../../../evaluation/vbench_t2v/README.md)

```sh
GPU_ID=0 python3 evaluation/vbench_t2v/evaluate.py --model bernini_r_1_3b_diffusers
```

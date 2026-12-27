# Wan2.1 LongCat step 1000 on Ascend 910B

The runner downloads [Wan2.1 1.3B](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B-Diffusers) and the [LongCat LoRA](https://huggingface.co/lightx2v/Wan2.1-T2V-1.3B-longcat-step1000). Each clip has 81 frames at 832 × 480 and 16 fps.

```bash
bash tianyi/platforms/Ascend_910B/wan21_longcat_step1000/run.sh --prompt 'a person swimming in the ocean' --seed 42 --output /outputs/swimmer.mp4
```

Score the 15 [VBench prompts](../../../../evaluation/vbench_t2v/) across 16 dimensions.

```bash
python3 -m evaluation.vbench_t2v.evaluate_ascend910b --model wan21_longcat_step1000
```

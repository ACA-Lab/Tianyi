# HiAR on Ascend 910B

The runner downloads [HiAR](https://huggingface.co/jackyhate/HiAR) and [Wan 2.1](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B). Each clip has 81 frames at 832 × 480 and 16 fps.

```bash
bash tianyi/platforms/Ascend_910B/hiar/run.sh --prompt 'A train emerges from a tunnel into a green valley.' --seed 42 --output /outputs/train.mp4
```

Score the 15 [VBench prompts](../../../../evaluation/vbench_t2v/) with the timestep-first sampler.

```bash
python3 -m evaluation.vbench_t2v.evaluate_ascend910b --model hiar
```

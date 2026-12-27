# ShotStream on Ascend 910B

The runner downloads [ShotStream](https://huggingface.co/KlingTeam/ShotStream) and [Wan 2.1](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B). Each prompt produces a single shot of 81 frames at 832 × 480 and 16 fps.

```bash
bash tianyi/platforms/Ascend_910B/shotstream/run.sh --prompt 'A train emerges from a tunnel into a green valley.' --seed 42 --output /outputs/train.mp4
```

Score the 15 [VBench prompts](../../../../evaluation/vbench_t2v/).

```bash
python3 -m evaluation.vbench_t2v.evaluate_ascend910b --model shotstream
```

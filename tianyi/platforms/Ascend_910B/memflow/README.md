# MemFlow on Ascend 910B

The runner downloads [MemFlow](https://huggingface.co/KlingTeam/MemFlow) and [Wan 2.1](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B). Each clip has 117 frames at 832 × 480 and 16 fps.

```bash
bash tianyi/platforms/Ascend_910B/memflow/run.sh --prompt 'A sailboat crosses a lake at sunrise.' --seed 42 --output /outputs/lake.mp4
```

Use the 15-prompt [VBench proxy](../../../../evaluation/vbench_t2v/) to score all 16 dimensions.

```bash
python3 -m evaluation.vbench_t2v.evaluate_ascend910b --model memflow
```

# Self-Forcing DMD on Ascend 910B

The runner downloads [Self-Forcing DMD](https://huggingface.co/gdhe17/Self-Forcing) and [Wan 2.1](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B) and generates 81 frames at 832 × 480.

```bash
bash tianyi/platforms/Ascend_910B/self_forcing_dmd/run.sh --prompt 'A heron glides over a river' --seed 42 --output /outputs/heron.mp4
```

Run the 15 [VBench](../../../../evaluation/vbench_t2v/) prompts and score all 16 dimensions.

```bash
python3 -m evaluation.vbench_t2v.evaluate_ascend910b --model self_forcing_dmd
```

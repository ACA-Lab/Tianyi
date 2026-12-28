# ROSE on Ascend 910B

Mark the object to remove in white on a black mask. The runner downloads [ROSE](https://huggingface.co/Kunbyte/ROSE) and [Wan2.1-Fun](https://huggingface.co/alibaba-pai/Wan2.1-Fun-1.3B-InP).

```bash
bash tianyi/platforms/Ascend_910B/rose/run.sh \
  --video /workspace/tianyi/models/rose/mug-motion.mp4 \
  --mask /workspace/tianyi/models/rose/mug-motion-mask.mp4 \
  --output /outputs/removed.mp4
```

The [ROSE-Bench](https://huggingface.co/datasets/Kunbyte/ROSE-Dataset) evaluation uses frames 36–52 of all 60 clips. Add `--score-only` to reuse generated videos.

```bash
python3 -m evaluation.rose_bench.evaluate_ascend910b
```

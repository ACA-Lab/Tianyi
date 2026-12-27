# RAVEN 1.3B on Ascend 910B

The [RAVEN checkpoint](https://huggingface.co/mvp-lab/RAVEN) and [Wan2.1 components](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B) download on first use. Four sampling steps produce 81 frames at 832 × 480 and 16 fps.

```bash
bash tianyi/platforms/Ascend_910B/raven/run.sh --prompt 'A person swimming in the ocean' --seed 42 --output /outputs/raven.mp4
```

The 15 [VBench prompts](../../../../evaluation/vbench_t2v/) scored 0.7357 on 910B and 0.7429 on A100 across 16 dimensions.

```bash
python3 -m evaluation.vbench_t2v.evaluate_ascend910b --model raven
```

# Bernini-R 1.3B on Ascend 910B

The runner downloads [Bernini-R 1.3B](https://huggingface.co/ByteDance/Bernini-R-1.3B-Diffusers) and generates 81 frames at 848 × 480 and 16 fps with [40 UniPC steps](../../../models/bernini_r_1_3b_diffusers/config.json).

```bash
bash tianyi/platforms/Ascend_910B/bernini_r_1_3b_diffusers/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/swimmer.mp4
```

The mean over 16 [VBench](../../../../evaluation/vbench_t2v/) dimensions was **0.704740** on 15 prompts.

```bash
python3 -m evaluation.vbench_t2v.evaluate_ascend910b --model bernini_r_1_3b_diffusers
```

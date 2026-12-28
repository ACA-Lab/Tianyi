# Linum-v2 720p on Ascend 910B

The runner downloads the [DiT, text encoder and VAE](https://huggingface.co/Linum-AI/linum-v2-720p). Each clip has 49 frames at 1280 × 720 and 24 fps.

```bash
bash tianyi/platforms/Ascend_910B/linum_v2_720p/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/swimming.mp4
```

To score all 15 prompts on the [VBench proxy](../../../../evaluation/vbench_t2v/), run

```bash
python3 -m evaluation.vbench_t2v.evaluate_ascend910b --model linum_v2_720p
```

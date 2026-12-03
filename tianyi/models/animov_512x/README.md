# Animov 512x

Run the FP16 animation checkpoint with DDIM on one A100. The original evaluation prepended `anime, ` to every prompt. The A100 evaluation used 15 steps and guidance 7.5. Each clip has 8 frames at 256 × 256 and 8 FPS. [Published weights](https://huggingface.co/strangeman3107/animov-512x/tree/99b47714abed5d96c1ca9edc640f511b60ca579d) · [Sampling settings](config.json)

```bash
bash tianyi/models/animov_512x/run.sh --prompt 'a person swimming in the ocean' --seed 42 --output /outputs/animov_512x/swimmer.mp4
```

All 15 videos decoded. The mean over the 16 VBench dimensions was **0.431368**. [VBench evaluation](../../../evaluation/vbench_t2v/README.md)

```bash
python3 evaluation/vbench_t2v/evaluate.py --model animov_512x
```

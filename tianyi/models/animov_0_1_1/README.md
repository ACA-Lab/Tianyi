# Animov 0.1.1

Run the FP16 animation checkpoint with its DDIM scheduler on one A100. The A100 evaluation used 15 steps and guidance 7.5. Each clip has 8 frames at 256 × 256 and 8 FPS. [Published weights](https://huggingface.co/strangeman3107/animov-0.1.1/tree/8476fba4d1f3a35645e8800394da44164f4a769e) · [Sampling settings](config.json)

```bash
bash tianyi/models/animov_0_1_1/run.sh --prompt 'a person swimming in the ocean' --seed 42 --output /outputs/animov_0_1_1/swimmer.mp4
```

All 15 videos decoded. The mean over the 16 VBench dimensions was **0.644666**. [VBench evaluation](../../../evaluation/vbench_t2v/README.md)

```bash
python3 evaluation/vbench_t2v/evaluate.py --model animov_0_1_1
```

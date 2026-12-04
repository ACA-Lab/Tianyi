# OnlyFlow on VACE

The evaluation uses the ten grayscale video-to-video cases from the official VACE real-source index. It feeds the original English prompts, first-frame references, and RAFT motion conditions to OnlyFlow. Seeds are 42–51.

```bash
GPU_ID=0 python3 -m evaluation.onlyflow_vace.evaluate
```

The scorer compares flow directions on pixels with motion magnitudes above one pixel in both clips. It uses lossless generated frames, averages the valid frame-pair scores within each clip, and weights the ten clips equally. The archived run scored **0.323505** across 374 comparable frame pairs. This measures motion agreement on this subset. Training overlap is unknown.

[VACE Benchmark](https://huggingface.co/datasets/ali-vilab/VACE-Benchmark) · [OnlyFlow weights](https://huggingface.co/obvious-research/onlyflow)

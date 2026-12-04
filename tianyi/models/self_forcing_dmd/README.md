# Self-Forcing DMD

The A100 run used the author's four-step DMD sampler with EMA weights and PyTorch SDPA. It generated 81 frames at 832 × 480 and 16 fps. [DMD weights](https://huggingface.co/gdhe17/Self-Forcing/tree/2f8b779212da279d212c22a509b66ad6552f350e) · [Wan 2.1 components](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B/tree/37ec512624d61f7aa208f7ea8140a131f93afc9a) · [Sampling settings](config.json)

```bash
bash tianyi/models/self_forcing_dmd/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/self-forcing.mp4
python3 evaluation/vbench_t2v/evaluate.py --model self_forcing_dmd
```

The archived 15-video VBench score is **0.740359**, the mean of 16 dimensions.

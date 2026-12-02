# LTX-Video 0.9.1

Generate a 161-frame clip on one A100.

```bash
bash tianyi/models/ltx_video_0_9_1/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/ltx_video_0_9_1/swimmer.mp4
```

The archived run used BF16 and model CPU offload. It generated frames at 704 × 480 with 50 sampling steps and guidance scale 3. The model receives a frame rate of 25 for conditioning, and the encoder writes the H.264 clip at 24 fps. [Checkpoint](https://huggingface.co/a-r-r-o-w/LTX-Video-0.9.1-diffusers/tree/d1f5a9f462ff42bb3d5b0a4468c058ea4acd27bb) · [Generation settings](config.json)

Run the 15-prompt text-to-video evaluation:

```bash
python3 evaluation/vbench_t2v/evaluate.py --model ltx_video_0_9_1
```

All 15 archived clips decoded successfully. Their mean across the 16 VBench dimensions was **0.592162**. [VBench evaluation](../../../evaluation/vbench_t2v/README.md)

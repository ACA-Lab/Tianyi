# LTX-Video 0.9.1 on Ascend 910B

The first run downloads [LTX-Video 0.9.1](https://huggingface.co/a-r-r-o-w/LTX-Video-0.9.1-diffusers/tree/d1f5a9f462ff42bb3d5b0a4468c058ea4acd27bb). The model uses 25 fps for conditioning and writes 161 frames at 704 × 480 and 24 fps.

```bash
bash tianyi/platforms/Ascend_910B/ltx_video_0_9_1/run.sh \
    --prompt 'a person swimming in ocean' --seed 42 --output /outputs/swimmer.mp4
```

```bash
python3 -m evaluation.vbench_t2v.evaluate_ascend910b --model ltx_video_0_9_1
```

On the 15 [VBench prompts](../../../../evaluation/vbench_t2v/fixtures.json), the mean across 16 dimensions was **0.589345** on 910B and **0.592162** on A100.

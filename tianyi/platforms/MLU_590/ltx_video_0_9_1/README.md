# LTX-Video 0.9.1 on MLU590

LTX-Video 0.9.1 generates a video from a text prompt. The BF16 Diffusers checkpoint uses model CPU offload and generates 161 frames at 704 × 480 with 50 steps and guidance 3. The model uses a conditioning frame rate of 25, and the H.264 output plays at 24 FPS. [Checkpoint](https://huggingface.co/a-r-r-o-w/LTX-Video-0.9.1-diffusers/tree/d1f5a9f462ff42bb3d5b0a4468c058ea4acd27bb) · [Settings](../../../models/ltx_video_0_9_1/config.json)

```bash
bash tianyi/platforms/MLU_590/ltx_video_0_9_1/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/ltx_video_0_9_1/swimmer.mp4
```

Run the same 15 VBench prompts used on A100. The archived mean across 16 dimensions was **0.596770** on MLU590 and **0.592162** on A100.

```bash
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model ltx_video_0_9_1
```

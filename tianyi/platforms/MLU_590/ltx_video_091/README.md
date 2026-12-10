# Lightricks LTX-Video 0.9.1 on MLU590

LTX-Video 0.9.1 generates video from text. This BF16 checkpoint stays on one MLU590 with VAE tiling enabled. It produces 161 frames at 704 × 480 in 50 steps and writes H.264 video at 24 FPS. [Checkpoint](https://huggingface.co/Lightricks/LTX-Video-0.9.1/tree/0dfb9a9b26f48256bbafc4e9fa337445ff76dc1c) · [Settings](../../../models/ltx_video_091/config.json)

```bash
bash tianyi/platforms/MLU_590/ltx_video_091/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/ltx_video_091/swimmer.mp4
```

The 15-prompt VBench T2V run scored **0.591197** on MLU590 and **0.588358** on A100, averaged over the 16 dimensions.

```bash
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model ltx_video_091
```

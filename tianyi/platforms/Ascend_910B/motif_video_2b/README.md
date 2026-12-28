# Motif-Video 2B on Ascend 910B

The runner downloads [Motif-Video 2B](https://huggingface.co/Motif-Technologies/Motif-Video-2B) and generates 121 frames at 1280 × 736 and 24 fps.

```bash
tianyi/platforms/Ascend_910B/motif_video_2b/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/swimmer.mp4
python3 -m evaluation.vbench_t2v.evaluate_ascend910b --model motif_video_2b
```

Across 15 clips, the mean over 16 [VBench dimensions](../../../../evaluation/vbench_t2v/) was **0.602041** on 910B and **0.587490** on A100.

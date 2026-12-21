# CLIP4Clip on MSR-VTT

The benchmark uses 15 matched video/caption pairs from the [MSR-VTT (2016) 1K test split](https://huggingface.co/datasets/VLM2Vec/MSR-VTT). It samples with seed 42 from 128 pairs whose public source video was available and at most 20 MB. The fixture records the original intervals and download URLs. The evaluator trims and encodes the intervals with the CUDA 12.4 image's FFmpeg 4.4.2, then runs inference on one A100.

```bash
bash scripts/run_a100.sh a100-cu124-py310-ffmpeg44 \
    python -m evaluation.msrvtt_clip4clip.evaluate --output-dir outputs/clip4clip
```

Recall@k measures how often the matching clip or caption appears in the first k ranks among the 15 candidates. The archived run scored **0.60 text-to-video R@1**, **1.00 text-to-video R@5**, and **0.667 video-to-text R@1**. These scores use the 15-pair candidate pool.

Use `--prepare-only` with the `a100-cu124-py310-ffmpeg44-cpu` profile to cache the clips. Use `--score-only` with `a100-cu124-py310-cpu` to score the saved similarity matrix.

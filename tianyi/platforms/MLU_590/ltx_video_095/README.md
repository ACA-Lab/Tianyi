# LTX-Video 0.9.5 on MLU590

LTX-Video 0.9.5 generates a 161-frame clip from a text prompt. The MLU
runs the text encoder, transformer and VAE in BF16. The CPU builds the
rotary position tables and holds inactive components.

## Inference

Run from the repository root. The first run downloads the
[Lightricks checkpoint](https://huggingface.co/Lightricks/LTX-Video-0.9.5/tree/e58e28c39631af4d1468ee57a853764e11c1d37e).

```bash
bash tianyi/platforms/MLU_590/ltx_video_095/run.sh \
    --prompt 'a person swimming in ocean' --seed 42 \
    --output /outputs/ltx_video_095/swimmer.mp4
```

Both platforms use [704 × 480 and 50 steps](../../../models/ltx_video_095/config.json)
with guidance 3. The model uses 25 fps for temporal positions. The
video writer encodes the same 161 frames at 24 fps.

## Evaluation

```bash
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model ltx_video_095
```

[VBench T2V](../../../../evaluation/vbench_t2v/README.md) scores 15 clips
on CPU. The 16-dimension mean was **0.610219** on MLU590 and **0.609635**
on A100.

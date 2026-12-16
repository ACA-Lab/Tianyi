# DimensionX on Neu3D

Follow the [C500 setup](../../tianyi/platforms/MUXI_C500/dimensionx/README.md)
and run this command from the repository root.

```sh
python3 -m evaluation.dimensionx_neu3d.evaluate_MUXIC500
```

The runner downloads three [Neu3D coffee-martini images](https://huggingface.co/datasets/2inf/Neural-3D-Video-Dataset).
It starts from camera 1 at time 1 and uses the [A100 protocol](protocol.json)
to generate nine 720 × 480 frames at 8 fps with seed 42 and ten denoising steps.
The video and scores are saved as `generated.mp4` and `metrics.json` under
`outputs/dimensionx/neu3d_c500/`. Use `--score-only` to reuse the video.

The evaluator extracts Inception-v3 pool3 features from frames 0, 4 and 8
and compares them with camera 0 at times 0 and 18. Unpaired polynomial KID
was **0.893718** on C500 and **0.916043** on A100. This small sample gives
a high-variance estimate. Both clips showed flicker in later frames, which
the frame-based score does not measure.

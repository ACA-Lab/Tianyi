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

The evaluator uses the A100 decoder and Inception-v3 weights. It compares
frames 0, 4 and 8 with camera 0 at times 0 and 18 using unpaired polynomial
KID. With only three generated frames and two references, the estimate has
high variance and does not measure flicker between frames.

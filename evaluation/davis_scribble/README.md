# DAVIS sparse-scribble animation

The benchmark takes the first 16 RGB frames of each of the first 15 DAVIS 2017 validation sequences, resizes them to 512 × 288 with Lanczos and extracts 3-pixel contours from the foreground masks at frames 0, 8 and 15. Each sequence has a manually written caption and seed 42 plus its zero-based position. [DAVIS](https://davischallenge.org/davis2017/code.html) · [Captions](captions.json)

The scorer decodes the generated H.264 videos to RGB, pools the squared pixel error within each clip and averages the 15 PSNR values. It also reports mean SSIM over non-overlapping 8 × 8 RGB blocks and a baseline that linearly interpolates between the three RGB reference frames.

| Method | PSNR (dB) | Block SSIM |
| --- | ---: | ---: |
| SparseCtrl Scribble | 10.345681 | 0.177411 |
| RGB interpolation | 20.359088 | 0.574523 |

## MetaX C500

The [C500 runner](../../tianyi/platforms/MUXI_C500/animatediff_sparsectrl_scribble/README.md)
uses the same contours, captions and seeds as A100. Set `MUXI_RENDER_DEVICE`
to your assigned render node. The evaluator writes 15 MP4s and `metrics.json`
to `outputs/animatediff_sparsectrl_scribble/davis-muxic500/`.

```sh
python3 -m evaluation.davis_scribble.evaluate_MUXIC500 --model animatediff_sparsectrl_scribble
```

### Compare both runs with the same decoder

FFmpeg versions can produce different RGB values from the same H.264 clip.
The C500 evaluator uses FFmpeg 4.2.2. To score the A100 videos with that
decoder, copy the 15 MP4s from the A100 run's
`outputs/animatediff_sparsectrl_scribble/davis_scribble/` to a separate
directory on the C500 host. Keep their original filenames.

```sh
python3 -m evaluation.davis_scribble.evaluate_MUXIC500 \
  --model animatediff_sparsectrl_scribble --score-only \
  --output-dir outputs/animatediff_sparsectrl_scribble/a100-clips
```

This command runs on CPU and writes `metrics.json` alongside the copied
videos. With the same decoder, mean PSNR was **10.345681 dB** for A100 and
**10.449298 dB** for C500.

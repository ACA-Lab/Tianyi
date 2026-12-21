# Big Buck Bunny synthetic defocus

The evaluator downloads [Big Buck Bunny](https://download.blender.org/demo/movies/BBB/bbb_sunflower_1080p_30fps_normal.mp4.zip)
by the Blender Foundation (CC BY 3.0). The [five clips](cases.json)
start at frames 750, 3000, 6500, 9000 and 12000 of the 30 fps source.
Each contains 33 frames sampled at 24 fps. FFmpeg applies a Gaussian
blur in linear light (σ = 6, three steps) before downscaling. Both the
clean and blurred frames use 576 × 320 resolution.

## MetaX C500

Follow the [Deblur setup](../../tianyi/platforms/MUXI_C500/ltx23_deblur/README.md#inference)
and run from the repository root. The command prepares the clips,
restores each with seed 1106 and scores all 165 frames.

```sh
python3 -m evaluation.bbb_deblur.evaluate_MUXIC500 --model ltx23_deblur
```

The evaluator saves the frames, restored videos and `metrics.json` under
`outputs/ltx23_deblur/bbb_muxic500/`. It averages per-frame RGB PSNR
within each clip and uses FFmpeg for SSIM. Each clip has equal weight.
For each metric, the command prints the restored mean, the mean change
from the blurred input and the number of clips that improved.

Frame-paired scores can drop if an object moves or changes appearance
during restoration. This affects clips 1 and 3 in the A100 reference.

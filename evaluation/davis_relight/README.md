# DAVIS directional relighting

The five DAVIS 2017 validation clips cover five sunlight directions. Each clip uses its 33 center frames cropped and resized to 1280 × 704 at 24 fps. A shaded sphere and its projected shadow appear in a 143 × 143 patch at the upper right of the conditioning video. The paired synthetic target applies a directional exposure gradient and a warm tint in linear RGB. [DAVIS dataset and attribution](https://davischallenge.org/davis2017/code.html)

Seeds 42, 50, 58, 66 and 74 correspond to positions 0, 8, 16, 24 and 32 in the original 98-case manifest. The evaluator scores both the original footage and the generated clip against the synthetic target. It computes RGB PSNR and uniform-window 7 × 7 RGB SSIM for each frame, averages each clip, then averages the five directions.

## MetaX C500

Build the shared C500 image and set `MUXI_RENDER_DEVICE`. The C500 run
uses the same five DAVIS windows, light directions, seeds and CPU scorer
as A100. [Inference setup](../../tianyi/platforms/MUXI_C500/ltx23_relight/README.md)

```sh
python3 -m evaluation.davis_relight.evaluate_MUXIC500 --model ltx23_relight
```

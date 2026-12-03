# DAVIS directional relighting

The five DAVIS 2017 validation clips cover five sunlight directions. Each clip uses its 33 center frames cropped and resized to 1280 × 704 at 24 fps. A shaded sphere and its projected shadow appear in a 143 × 143 patch at the upper right of the conditioning video. The paired synthetic target applies a directional exposure gradient and a warm tint in linear RGB. [DAVIS dataset and attribution](https://davischallenge.org/davis2017/code.html)

Seeds 42, 50, 58, 66 and 74 correspond to positions 0, 8, 16, 24 and 32 in the original 98-case manifest. The evaluator scores both the original footage and the generated clip against the synthetic target. It computes RGB PSNR and uniform-window 7 × 7 RGB SSIM for each frame, averages each clip, then averages the five directions.

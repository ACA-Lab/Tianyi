# DAVIS sparse-scribble animation

The benchmark takes the first 16 RGB frames of each of the first 15 DAVIS 2017 validation sequences, resizes them to 512 × 288 with Lanczos and extracts 3-pixel contours from the foreground masks at frames 0, 8 and 15. Each sequence has a manually written caption and seed 42 plus its zero-based position. [DAVIS](https://davischallenge.org/davis2017/code.html) · [Captions](captions.json)

The scorer decodes the generated H.264 videos to RGB, pools the squared pixel error within each clip and averages the 15 PSNR values. It also reports mean SSIM over non-overlapping 8 × 8 RGB blocks and a baseline that linearly interpolates between the three RGB reference frames.

| Method | PSNR (dB) | Block SSIM |
| --- | ---: | ---: |
| SparseCtrl Scribble | 10.345681 | 0.177411 |
| RGB interpolation | 20.359088 | 0.574523 |

## MetaX C500

Use the shared C500 image and set `MUXI_RENDER_DEVICE` for inference. The evaluator
downloads DAVIS from its public source, recreates the three contours per clip and
uses the same 15 captions, seeds, and metric as A100. The C500 acceptance score
was **10.449298 dB**. [SparseCtrl inference](../../tianyi/platforms/MUXI_C500/animatediff_sparsectrl_scribble/README.md)

```sh
python3 -m evaluation.davis_scribble.evaluate_MUXIC500 --model animatediff_sparsectrl_scribble
```

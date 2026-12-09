# DAVIS synthetic subtitle removal

```sh
python3 evaluation/davis_subtitle_removal/evaluate.py --model clear_cogvideox
```

Each of 15 DAVIS 2017 validation sequences supplies its first 49 RGB frames. The evaluator center-crops them to 720 × 480 and overlays one English caption in 25-pixel bold DejaVu Sans, with a two-pixel black stroke and an 18-pixel bottom margin. It encodes the input clips at 24 fps using H.264 CRF 18, fast preset. Seeds are 42 through 56 in caption-list order. [DAVIS 2017](https://davischallenge.org/davis2017/code.html) · [Captions](captions.json)

The primary score compares decoded MPEG-4 Part 2 output frames against the original clean crops inside each caption box plus a four-pixel margin. Frame PSNR uses RGB values scaled to [0, 1]. SSIM uses an 11 × 11 Gaussian with σ = 1.5 and excludes the five-pixel border. The evaluator averages the 49 frame scores within each clip, then the 15 clip means.

| Prediction | Subtitle PSNR (dB) | Full-frame PSNR (dB) | Subtitle SSIM | Full-frame SSIM |
| --- | ---: | ---: | ---: | ---: |
| Subtitled input | 9.437679 | 22.565700 | 0.130306 | 0.929957 |
| Decoder RGB | 11.325890 | 19.030921 | 0.108298 | 0.631309 |
| Output MP4 | 11.306767 | 19.024771 | 0.106155 | 0.627683 |

The C500 evaluation uses the same clips, seeds and scoring code. Its archived
output MP4 scored 11.30200 dB subtitle PSNR. [C500 inference](../../tianyi/platforms/MUXI_C500/clear_cogvideox/README.md)

```sh
python3 -m evaluation.davis_subtitle_removal.evaluate_MUXIC500
```

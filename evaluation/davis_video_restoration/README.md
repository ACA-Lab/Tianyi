# DAVIS video restoration

The benchmark selects zero-based windows 0, 24, 49, 74 and 99 from a 100-window DAVIS 2017 validation subset. It encodes 17 consecutive RGB frames at 24 fps and builds a 576 × 320 lossless FFV1 reference with a Lanczos resize and center crop. Each model's configured degradation is applied to that reference. The decoded PNG guides are the only visual conditioning input. Seeds are 42, 66, 91, 116 and 141. [DAVIS dataset and attribution](https://davischallenge.org/davis2017/code.html)

For Ungrade, FFmpeg applies a warm color balance, contrast 1.3 and saturation 1.5, then encodes at H.264 CRF 18. The evaluator compares decoded output and reference RGB pixels using PSNR and Gaussian 11 × 11 SSIM with σ = 1.5 and sample covariance. It averages 17 frame scores within each clip and then the five clip scores.

DeArchive downscales each reference to 288 × 160, converts it to grayscale, applies a Gaussian blur with σ = 1, adjusts contrast and gamma, then upscales to 576 × 320 and encodes at H.264 CRF 18. Both hosts use scalar FFmpeg filters and decoding. The x264 encoder uses AVX2 for all five clips so the guide images match across CPUs.

Uncompress degrades each reference at H.264 CRF 44. It also scores LPIPS-AlexNet v0.1 on CPU, comparing each pair of RGB frames in [−1, 1] and averaging by frame and clip. The torchvision AlexNet weights download automatically. [LPIPS](https://github.com/richzhang/PerceptualSimilarity)

## MetaX C500

Build the [shared C500 image](../../dockerfiles/Dockerfile_MUXIC500) and set
`MUXI_RENDER_DEVICE` to the assigned render node. DeArchive and
[Ungrade](../../tianyi/platforms/MUXI_C500/ltx23_ungrade/README.md) use the
same five DAVIS windows, seeds, degradation settings and metrics as their
A100 counterparts. The shared DAVIS preprocessing step encodes the degraded
clips with x264 in AVX2 mode to reproduce the original guide frames.

~~~sh
python3 -m evaluation.davis_video_restoration.evaluate_MUXIC500 --model ltx23_dearchive
python3 -m evaluation.davis_video_restoration.evaluate_MUXIC500 --model ltx23_ungrade
~~~

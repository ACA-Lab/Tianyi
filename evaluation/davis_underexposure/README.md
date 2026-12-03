# DAVIS synthetic underexposure

The five paired windows come from bike-packing, cows, gold-fish, loading and soapbox in DAVIS 2017 validation. Each contains 17 consecutive frames encoded at 576 × 320 and 24 fps. Seeds 43, 68, 90, 112 and 140 follow their zero-based positions in the original 100-window manifest. FFmpeg sets brightness to −0.28, contrast to 0.65 and saturation to 0.55 before encoding the dark input. [DAVIS dataset and attribution](https://davischallenge.org/davis2017/code.html)

PSNR uses one RGB mean squared error over each clip. SSIM averages full-frame RGB SSIM over 17 frames, using an 11 × 11 Gaussian window with σ = 1.5, reflected borders and population covariance. The same metrics compare the input and the generated video with the paired clean reference. The five clips receive equal weight.

# DAVIS synthetic underexposure

The five paired windows come from bike-packing, cows, gold-fish, loading and soapbox in DAVIS 2017 validation. Each contains 17 consecutive frames encoded at 576 × 320 and 24 fps. Seeds 43, 68, 90, 112 and 140 follow their zero-based positions in the original 100-window manifest. FFmpeg sets brightness to −0.28, contrast to 0.65 and saturation to 0.55 before encoding the dark input. [DAVIS dataset and attribution](https://davischallenge.org/davis2017/code.html)

PSNR uses one RGB mean squared error over each clip. SSIM averages full-frame RGB SSIM over 17 frames, using an 11 × 11 Gaussian window with σ = 1.5, reflected borders and population covariance. The same metrics compare the input and the generated video with the paired clean reference. The five clips receive equal weight.

## MetaX C500

Follow the [Black Magic setup](../../tianyi/platforms/MUXI_C500/ltx23_black_magic/README.md#inference)
for the shared image and sampling table. Run from the repository root.

```sh
python3 -m evaluation.davis_underexposure.evaluate_MUXIC500 --model ltx23_black_magic
```

The evaluator downloads [DAVIS 2017](https://data.vision.ee.ethz.ch/csergi/share/davis/DAVIS-2017-trainval-480p.zip),
prepares the five pairs and restores them in order in one ComfyUI process.
Each sequence has a directory under `outputs/ltx23_black_magic/davis_muxic500/`
with the clean, dark and restored videos. The same output root contains
`metrics.json` with per-clip scores and their means.

On C500, the five restored clips averaged 13.566832 dB PSNR and 0.607470
SSIM. The same clips on A100 averaged 13.558449 dB and 0.607132. These
scores measure fidelity under synthetic darkening.

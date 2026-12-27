# LTX-2.3 Colorizer on Ascend 910B

Use a grayscale MP4 with an audio track and a PNG of its first frame. The runner downloads the [Colorizer LoRA](https://huggingface.co/DoctorDiffusion/LTX-2.3-IC-LoRA-Colorizer) and [base weights](../../../models/ltx23_colorizer/config.json).

```sh
bash tianyi/platforms/Ascend_910B/ltx23_colorizer/run.sh --video /outputs/gray.mp4 \
  --first-frame /outputs/first.png --output /outputs/colorized.mp4
```

Measure PSNR, SSIM and color consistency on 100 clips from [DAVIS 2017](https://davischallenge.org/davis2017/code.html).

```sh
python3 -m evaluation.davis_colorizer.evaluate_ascend910b
```

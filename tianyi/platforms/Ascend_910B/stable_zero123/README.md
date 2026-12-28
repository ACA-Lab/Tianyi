# Stable Zero123 on Ascend 910B

The runner downloads [Stable Zero123](https://huggingface.co/stabilityai/stable-zero123) and [CLIP ViT-L/14](https://github.com/openai/CLIP). The checkpoint is for [non-commercial research](https://huggingface.co/stabilityai/stable-zero123/blob/main/LICENSE_stable_zero123.md).

```sh
tianyi/platforms/Ascend_910B/stable_zero123/run.sh \
  --image /workspace/tianyi/models/stable_zero123/mug.png --azimuth 90 --output /outputs/stable_zero123.png
python3 -m evaluation.gso_zero123.evaluate_ascend910b --model stable_zero123
```

The evaluator downloads the [GSO renderings](https://drive.google.com/uc?id=1tKHhH-L1viCvTuBO1xg--B_ioK7JUrrE) and scores four nominal views of each of ten objects. PSNR was **10.15383 dB** and global SSIM **0.40257** (A100 **10.15229 dB** and **0.40241**).

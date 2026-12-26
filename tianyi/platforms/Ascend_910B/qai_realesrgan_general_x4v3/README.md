# Qualcomm Real-ESRGAN General x4v3 on Ascend 910B

Upscale a 128 × 128 RGB patch with the [Qualcomm AI Hub export](https://qaihub-public-assets.s3.us-west-2.amazonaws.com/qai-hub-models/models/real_esrgan_general_x4v3/releases/v0.59.0/real_esrgan_general_x4v3-onnx-float.zip).

```bash
bash tianyi/platforms/Ascend_910B/qai_realesrgan_general_x4v3/run.sh --image /workspace/tianyi/models/qai_realesrgan_general_x4v3/portrait-128.png --output /outputs/upscaled.png
```

Measure RGB PSNR and SSIM on 96 [Commons portraits](../../../../evaluation/commons_portraits/).

```bash
python3 -m evaluation.commons_portraits.evaluate_ascend910b --model qai_realesrgan_general_x4v3
```

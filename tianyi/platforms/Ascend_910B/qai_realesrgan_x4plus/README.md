# Qualcomm Real-ESRGAN x4plus on Ascend 910B

Upscale a 128 × 128 RGB patch with the [Qualcomm AI Hub export](https://qaihub-public-assets.s3.us-west-2.amazonaws.com/qai-hub-models/models/real_esrgan_x4plus/releases/v0.60.0/real_esrgan_x4plus-onnx-float.zip).

```bash
bash tianyi/platforms/Ascend_910B/qai_realesrgan_x4plus/run.sh --image /workspace/tianyi/models/qai_realesrgan_x4plus/bench-128.png --output /outputs/upscaled.png
```

Measure RGB PSNR and SSIM on 900 [DIV2K patches](../../../../evaluation/div2k_grid_sr/).

```bash
python3 -m evaluation.div2k_grid_sr.evaluate_ascend910b --model qai_realesrgan_x4plus
```

# Qualcomm Real-ESRGAN General x4v3 on MLU590

This Real-ESRGAN export restores a 128 × 128 RGB patch at 4× resolution. The runner downloads the same [Qualcomm FP32 ONNX graph and weights](https://huggingface.co/qualcomm/Real-ESRGAN-General-x4v3/tree/e12a7dcde3df0cf4315c648e0b5e4ca4f43d6904) as A100 and executes the operators with PyTorch on MLU590.

Example input · [portrait-128.png](../../../models/qai_realesrgan_general_x4v3/portrait-128.png)

```sh
bash tianyi/platforms/MLU_590/qai_realesrgan_general_x4v3/run.sh \
  --image /workspace/tianyi/models/qai_realesrgan_general_x4v3/portrait-128.png \
  --output /outputs/upscaled.png
```

```sh
python3 evaluation/commons_portraits/evaluate_MLU590.py --model qai_realesrgan_general_x4v3
```

The evaluator downsamples 96 Wikimedia Commons portraits with bicubic interpolation and reports full-frame RGB PSNR and SSIM.

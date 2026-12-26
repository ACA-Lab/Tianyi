# Qualcomm Real-ESRGAN General x4v3 on MetaX C500

Real-ESRGAN upscales a 128 × 128 RGB patch to 512 × 512. C500 runs Qualcomm's v0.59.0 ONNX export through PyTorch. Both platforms use the published FP32 graph with TF32 allowed. The first run downloads the export and its weights. [Model card](https://huggingface.co/qualcomm/Real-ESRGAN-General-x4v3) · [Qualcomm release](https://qaihub-public-assets.s3.us-west-2.amazonaws.com/qai-hub-models/models/real_esrgan_general_x4v3/releases/v0.59.0/real_esrgan_general_x4v3-onnx-float.zip)

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the allocated render node.

Example input · [portrait-128.png](../../../models/qai_realesrgan_general_x4v3/portrait-128.png)

```sh
bash tianyi/platforms/MUXI_C500/qai_realesrgan_general_x4v3/run.sh \
  --image /workspace/tianyi/models/qai_realesrgan_general_x4v3/portrait-128.png \
  --output /outputs/upscaled.png
```

The [Wikimedia Commons evaluation](../../../../evaluation/commons_portraits/README.md) reconstructs 96 downsampled portraits and reports full-frame RGB PSNR and SSIM.

```sh
python3 -m evaluation.commons_portraits.evaluate_MUXIC500 --model qai_realesrgan_general_x4v3
```

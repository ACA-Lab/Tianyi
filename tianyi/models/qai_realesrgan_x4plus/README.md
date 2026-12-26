# Qualcomm Real-ESRGAN x4plus

Qualcomm's v0.60.0 release exports the FP32 x4plus network as an ONNX graph with external weights. It accepts 128 × 128 RGB patches and produces 512 × 512 reconstructions. [Model card](https://huggingface.co/qualcomm/Real-ESRGAN-x4plus) · [Qualcomm release archive](https://qaihub-public-assets.s3.us-west-2.amazonaws.com/qai-hub-models/models/real_esrgan_x4plus/releases/v0.60.0/real_esrgan_x4plus-onnx-float.zip)

Example input · [bench-128.png](bench-128.png)

```sh
bash tianyi/models/qai_realesrgan_x4plus/run.sh --image /workspace/tianyi/models/qai_realesrgan_x4plus/bench-128.png --output /outputs/x4plus.png
python3 evaluation/div2k_grid_sr/evaluate.py --model qai_realesrgan_x4plus
```

Run `M001623-sr-01` reconstructed nine patches from each of the 100 DIV2K validation pairs using one A100 and ONNX Runtime 1.19.2. Mean RGB PSNR was **25.97223887583304 dB** and mean RGB SSIM was **0.7089043263**. [Evaluation](../../../evaluation/div2k_grid_sr/README.md)

The A100 launcher disables TF32 to match the C500 FP32 run. With those settings the same 900 patches scored **25.971668 dB** mean PSNR and **0.7089248632** mean SSIM.

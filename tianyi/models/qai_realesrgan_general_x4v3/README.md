# Qualcomm Real-ESRGAN General x4v3

Run the Qualcomm AI Hub FP32 ONNX export on a 128 × 128 RGB image. The graph returns a 512 × 512 reconstruction. The launcher uses ONNX Runtime GPU 1.19.2 and downloads the model and external tensor data together from the official v0.59.0 release. [Model card and releases](https://huggingface.co/qualcomm/Real-ESRGAN-General-x4v3/tree/e12a7dcde3df0cf4315c648e0b5e4ca4f43d6904)

Example input · [portrait-128.png](portrait-128.png)

```sh
bash tianyi/models/qai_realesrgan_general_x4v3/run.sh --image /workspace/tianyi/models/qai_realesrgan_general_x4v3/portrait-128.png --output /outputs/upscaled.png
python3 evaluation/commons_portraits/evaluate.py --model qai_realesrgan_general_x4v3
```

On one A100, the 96 Commons reconstructions averaged **26.380809 dB** full-frame RGB PSNR and **0.811080** SSIM. [Evaluation](../../../evaluation/commons_portraits/README.md)

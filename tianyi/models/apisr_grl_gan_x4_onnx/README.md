# APISR GRL-GAN x4 ONNX

Xenova's FP32 export accepts a 64 × 64 RGB input and produces 256 × 256 pixels. The runner uses ONNX Runtime 1.19.2 with the CUDA execution provider. Graph optimizations, memory reuse and memory patterns are disabled to match the evaluated graph. [Checkpoint](https://huggingface.co/Xenova/4x_APISR_GRL_GAN_generator-onnx/tree/5e55535f4fce1f4b3e4ab1c24835b86f08e7ba8f)

Example input · [bench-64.png](bench-64.png)

```sh
bash tianyi/models/apisr_grl_gan_x4_onnx/run.sh --image /workspace/tianyi/models/apisr_grl_gan_x4_onnx/bench-64.png --output /outputs/apisr.png
python3 evaluation/set14_center_sr/evaluate.py --model apisr_grl_gan_x4_onnx
```

Run `M002262-apisr-set14-centerpatch-x4-20261108` scored 14 Set14 center patches on one A100. Mean luminance PSNR was **20.24048164570073 dB**, luminance SSIM was **0.5798539242574147**, and RGB PSNR was **18.35384356195619 dB**. Set14 contains natural and scanned images, while APISR was trained for anime restoration. [Evaluation](../../../evaluation/set14_center_sr/README.md)

# NAFNet-SIDD-width64 ONNX

This entrypoint uses the original `NAFNet-SIDD-width64.onnx` file, one A100 and ONNX Runtime 1.20.2. It converts RGB8 to float32 NCHW in [0, 1] and rounds the denoised tensor back to RGB8 at its native resolution. The ONNX graph consumes one tensor. Prompt and seed are recorded for the benchmark and do not affect the deterministic denoiser. [Checkpoint](https://huggingface.co/deepghs/image_restoration/tree/77885239ff28876d6b37dd080ab86aa1de2c49cc)

Example input · [bench-noisy.png](bench-noisy.png)

```sh
bash tianyi/models/nafnet_sidd_onnx/run.sh \
  --image /workspace/tianyi/models/nafnet_sidd_onnx/bench-noisy.png \
  --prompt 'Remove the noise and keep the details of the bench.' \
  --seed 42 --output /outputs/result.png
```

The shared launcher requires a prompt. This model uses only the image inputs.

## Evaluation

```bash
python3 -m evaluation.sidd_denoise.evaluate --model nafnet_sidd_onnx
```

M000480 generated all 50 blocks in `M000480-edit-21` using CUDAExecutionProvider. The ImgEdit Judge mean was **1.56/5**, or **0.312**, with zero ordering violations. [Dataset and scoring](../../../evaluation/sidd_denoise/README.md)

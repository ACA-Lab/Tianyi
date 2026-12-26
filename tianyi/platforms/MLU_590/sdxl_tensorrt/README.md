# SDXL TensorRT on MLU590

This runner converts the CLIP and UNet graphs from [Stability AI's SDXL TensorRT release](https://huggingface.co/stabilityai/stable-diffusion-xl-1.0-tensorrt) to PyTorch for MLU590. It uses the [A100 configuration](../../../models/sdxl_tensorrt/config.json) with 30 Euler steps, guidance 5 and an FP32 VAE decoder.

## Inference

Prepare the [shared noise tables](../chronoedit_14b/README.md#inference) once. The runner downloads the ONNX graphs from Hugging Face and the tokenizers, scheduler and VAE from ModelScope. Each request runs one warm-up before saving the 1024 × 1024 image with the same seed.

```sh
bash tianyi/platforms/MLU_590/sdxl_tensorrt/run.sh \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) runs 100 prompts with seeds 42–141. The CPU scorer averages the single-object and two-object accuracies.

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model sdxl_tensorrt
```

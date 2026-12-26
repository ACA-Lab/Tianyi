# Stable Diffusion 3.5 Large on MLU590

This port executes the BF16 SD 3.5 Large graphs from the TensorRT release through PyTorch on MLU590. It uses the original Torch CLIP encoders and the same 30-step FlowMatch Euler schedule. The T5 encoder, denoiser and VAE move to the card as needed.

## Inference

Accept the terms for [the base model](https://huggingface.co/stabilityai/stable-diffusion-3.5-large) and [the TensorRT release](https://huggingface.co/stabilityai/stable-diffusion-3.5-large-tensorrt), then set `HF_TOKEN` to a token with access.

```bash
bash tianyi/platforms/MLU_590/sd35_large_tensorrt/run.sh --prompt "A photograph of a red bicycle." --seed 42 --output /outputs/sd35.png
```

## Evaluation

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model sd35_large_tensorrt
```

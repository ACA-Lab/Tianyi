# Clarity v3 on Ascend 910B

[Clarity v3](https://huggingface.co/nDimensional/Clarity) uses the [SD 1.5 configuration](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5) and the [MSE VAE](https://huggingface.co/stabilityai/sd-vae-ft-mse-original) for FP32 decoding.

```bash
bash tianyi/platforms/Ascend_910B/clarity_v3/run.sh --prompt 'A lighthouse on a rocky coast at sunset' --seed 42 --output /outputs/clarity_v3.png
```

Score the first 100 [GenEval prompts](../../../../evaluation/geneval/) on CPU.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model clarity_v3
```

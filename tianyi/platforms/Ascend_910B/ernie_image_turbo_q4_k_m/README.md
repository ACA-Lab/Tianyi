# ERNIE-Image Turbo Q4_K_M on Ascend 910B

The runner downloads the [denoiser](https://huggingface.co/unsloth/ERNIE-Image-Turbo-GGUF) and [encoders and VAE](https://huggingface.co/Comfy-Org/ERNIE-Image). The prompt enhancer uses seed 0. The command sets the image seed for eight Euler steps at 1024 × 1024.

```bash
bash tianyi/platforms/Ascend_910B/ernie_image_turbo_q4_k_m/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

Generate and score the first 100 [GenEval prompts](../../../../evaluation/geneval/).

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model ernie_image_turbo_q4_k_m
```

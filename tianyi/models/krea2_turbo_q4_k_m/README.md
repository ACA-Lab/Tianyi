# Krea 2 Turbo Q4_K_M

Use the Krea 2 Turbo Q4_K_M denoiser with its Qwen3 VL text encoder, zero negative conditioning and the Qwen-Image VAE. The A100 workflow used 1280 × 720 images, 8 er_sde steps, the simple schedule and guidance 1. [Checkpoint](https://huggingface.co/vantagewithai/Krea-2-Turbo-GGUF/tree/390847e2835c16bdf82303731e3d35b874760d89) · [Workflow](workflow.json)

```sh
bash tianyi/models/krea2_turbo_q4_k_m/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/krea2_turbo_q4_k_m/bench.png
```

GenEval accepted 79/80 single-object images and 19/20 two-object images. Mean category accuracy was **0.96875**. [GenEval protocol](../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate.py --model krea2_turbo_q4_k_m
```

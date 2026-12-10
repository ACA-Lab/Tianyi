# ERNIE-Image Turbo Q4_K_M on MLU590

This is Unsloth's GGUF version of ERNIE-Image Turbo. The runner downloads the pinned GGUF checkpoint, Ministral text encoder, prompt enhancer, and VAE from Hugging Face. It uses the A100 ComfyUI graph with the native prompt enhancer, eight Euler steps, CFG 1, and 1024 × 1024 output. The MLU590 run used full model loading on one 80 GiB card. [Checkpoint](https://huggingface.co/unsloth/ERNIE-Image-Turbo-GGUF/tree/a38270280633a5d318a9f51c18ef95eefb07c423)

```sh
bash tianyi/platforms/MLU_590/ernie_image_turbo_q4_k_m/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/ernie_image_turbo_q4_k_m/bench.png
```

The 100-image GenEval run scored **0.91875** on MLU590 and **0.95000** on A100. [GenEval protocol](../../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model ernie_image_turbo_q4_k_m
```

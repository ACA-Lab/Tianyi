# FLUX.1 Lite 8B Alpha Q4_K_S on MLU590

This is city96's Q4_K_S GGUF release of FLUX.1 Lite 8B Alpha. It uses native ComfyUI GGUF decoding, the CLIP-L and T5-XXL text encoders, and the FLUX VAE. The shared graph produces 1024 × 1024 images with 28 Euler steps on the simple schedule, embedded guidance 3.5, and CFG 1. The archived MLU590 run used ComfyUI's high-VRAM mode. [Checkpoint](https://huggingface.co/city96/flux.1-lite-8B-alpha-gguf/tree/cc8c30e11b8c0c076b05249f211e6acd1ff0649c)

```sh
bash tianyi/platforms/MLU_590/city96_flux_lite_8b_alpha_q4_k_s/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/flux_lite/bench.png
```

Both platforms scored **0.73750** on the 100-image GenEval suite. [GenEval protocol](../../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model city96_flux_lite_8b_alpha_q4_k_s
```

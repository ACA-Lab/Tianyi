# FLUX.1 Schnell Q4_K_S on MLU590

This is city96's Q4_K_S GGUF release of FLUX.1 Schnell. The runner downloads the pinned GGUF, CLIP-L, T5-XXL, and FLUX VAE from Hugging Face. The A100 ComfyUI graph runs at 1024 × 1024 with four Euler steps on the simple schedule and CFG 1. The archived MLU590 run used full model loading on one 80 GiB card. [Checkpoint](https://huggingface.co/city96/FLUX.1-schnell-gguf/tree/f495746ed9c5efcf4661f53ef05401dceadc17d2)

```sh
bash tianyi/platforms/MLU_590/city96_flux_schnell_q4_k_s/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/flux_schnell/bench.png
```

The 100-image GenEval run scored **0.91875** on MLU590 and **0.89375** on A100. [GenEval protocol](../../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model city96_flux_schnell_q4_k_s
```

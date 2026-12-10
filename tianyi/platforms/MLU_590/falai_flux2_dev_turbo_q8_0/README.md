# FALAI FLUX.2-dev Turbo Q8_0 on MLU590

This workflow generates 768 × 768 images with the merged Q8_0 FLUX.2-dev Turbo transformer, an FP8 Mistral encoder and the FLUX.2 VAE. It downloads all three components from Hugging Face and shares the A100 graph with eight Euler steps and embedded guidance 4. [Checkpoint](https://huggingface.co/alb3530/Flux.2-dev-FALAI-Turbo-Merged-GGUF/tree/0db590119204d054fbc76e768e0f2d5f3729b731)

```sh
bash tianyi/platforms/MLU_590/falai_flux2_dev_turbo_q8_0/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/falai_flux2_turbo/bench.png
```

The 100-image GenEval run scored **0.99375** on both platforms. [GenEval protocol](../../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model falai_flux2_dev_turbo_q8_0
```

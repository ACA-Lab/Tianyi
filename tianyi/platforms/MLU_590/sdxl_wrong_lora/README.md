# SDXL Wrong LoRA on MLU590

[SDXL Wrong LoRA](https://huggingface.co/minimaxir/sdxl-wrong-lora/tree/c2db0c9d52b109f2eb09bb9175f7a92f8e1c6145) uses `wrong` as the negative prompt. The launcher downloads the pinned SDXL base, LoRA and FP16-corrected VAE. It uses the A100 sampling settings of 1,024 × 1,024 pixels, 50 Euler steps, guidance 5 and LoRA scale 1. The MLU entry approximates the CUDA initial FP16 noise with Philox.

```sh
tianyi/platforms/MLU_590/sdxl_wrong_lora/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model sdxl_wrong_lora
```

[GenEval](../../../../evaluation/geneval/README.md) scores 100 prompts on CPU. The archived scores were 0.89375 on A100 and 0.86875 on MLU590.

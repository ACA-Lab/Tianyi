# SDXL Wrong LoRA on Ascend 910B

The runner downloads [SDXL](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0), the [Wrong LoRA](https://huggingface.co/minimaxir/sdxl-wrong-lora) and the [FP16 VAE](https://huggingface.co/Linaqruf/animagine-xl-2.0/tree/main/vae). It uses `wrong` as the negative prompt.

```bash
bash tianyi/platforms/Ascend_910B/sdxl_wrong_lora/run.sh --prompt 'a wooden bench in a snowy park' --seed 42 --output /outputs/sdxl_wrong_lora.png
```

Score the first 100 [GenEval prompts](../../../../evaluation/geneval/) on CPU.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model sdxl_wrong_lora
```

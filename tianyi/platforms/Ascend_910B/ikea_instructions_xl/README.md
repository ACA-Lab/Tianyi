# IKEA Instructions XL on Ascend 910B

The first run downloads [SDXL 1.0](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0) and the [IKEA Instructions LoRA](https://huggingface.co/ostris/ikea-instructions-lora-sdxl). Sampling uses 50 Euler steps at 512 × 512.

```bash
tianyi/platforms/Ascend_910B/ikea_instructions_xl/run.sh \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

Score the first 100 [GenEval prompts](../../../../evaluation/geneval/) on CPU.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model ikea_instructions_xl
```

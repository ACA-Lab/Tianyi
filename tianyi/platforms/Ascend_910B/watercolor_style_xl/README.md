# Watercolor Style XL on Ascend 910B

The runner downloads [SDXL 1.0](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0) and the [Watercolor LoRA](https://huggingface.co/ostris/watercolor_style_lora_sdxl). The VAE decodes in FP32.

```bash
tianyi/platforms/Ascend_910B/watercolor_style_xl/run.sh \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

Score the first 100 [GenEval prompts](../../../../evaluation/geneval/) on CPU.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model watercolor_style_xl
```

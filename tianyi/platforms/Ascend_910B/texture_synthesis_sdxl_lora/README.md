# Texture Synthesis SDXL LoRA on Ascend 910B

Use the [SDXL base](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0) and [LoRA](https://huggingface.co/dog-god/texture-synthesis-sdxl-lora) with the [A100 settings](../../../models/texture_synthesis_sdxl_lora/config.json).

```bash
bash tianyi/platforms/Ascend_910B/texture_synthesis_sdxl_lora/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/texture_synthesis_sdxl_lora/bench.png
```

Run the first 100 [GenEval prompts](../../../../evaluation/geneval/) and score the images on CPU.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model texture_synthesis_sdxl_lora
```

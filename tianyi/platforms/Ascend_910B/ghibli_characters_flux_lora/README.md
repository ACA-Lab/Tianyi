# Ghibli Characters FLUX LoRA on Ascend 910B

Use [FLUX.1-dev](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev) with the [LoRA from Hugging Face](https://huggingface.co/alvarobartt/ghibli-characters-flux-lora) and [A100 settings](../../../models/ghibli_characters_flux_lora/config.json).

```bash
bash tianyi/platforms/Ascend_910B/ghibli_characters_flux_lora/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/ghibli_characters_flux_lora/bench.png
```

Run the first 100 [GenEval prompts](../../../../evaluation/geneval/) and score the images on CPU.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model ghibli_characters_flux_lora
```

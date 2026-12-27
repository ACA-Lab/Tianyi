# Jovie MJ5 FLUX LoRA on Ascend 910B

The runner downloads [FLUX.1-dev](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev) and the [MJ5 LoRA](https://huggingface.co/Jovie/Midjourney) and generates a 512 × 512 image with the [A100 settings](../../../models/jovie_flux_mj5/config.json).

```bash
bash tianyi/platforms/Ascend_910B/jovie_flux_mj5/run.sh --prompt 'A hillside village in the morning fog' --seed 42 --output /outputs/jovie_flux_mj5.png
```

Score the first 100 [GenEval prompts](../../../../evaluation/geneval/) on CPU.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model jovie_flux_mj5
```

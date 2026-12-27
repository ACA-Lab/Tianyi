# FLUX Dark Fantasy Illustration v2 LoRA on Ascend 910B

The runner downloads [FLUX.1-dev](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev) and the [Dark Fantasy Illustration v2 LoRA](https://huggingface.co/nerijs/dark-fantasy-illustration-flux) for 1024 × 1024 images.

```bash
bash tianyi/platforms/Ascend_910B/nerijs_flux_dark_fantasy/run.sh --prompt 'A snow-covered forest under the northern lights' --seed 42 --output /outputs/nerijs_flux_dark_fantasy.png
```

Score the first 100 [GenEval prompts](../../../../evaluation/geneval/) on CPU.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model nerijs_flux_dark_fantasy
```

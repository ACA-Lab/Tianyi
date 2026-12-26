# FLUX.1 Turbo Alpha on Ascend 910B

Use [FLUX.1-dev](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev) with the [LoRA from Hugging Face](https://huggingface.co/alimama-creative/FLUX.1-Turbo-Alpha) and [A100 settings](../../../models/flux_turbo_alpha/config.json).

```bash
bash tianyi/platforms/Ascend_910B/flux_turbo_alpha/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/flux_turbo_alpha/bench.png
```

Run the first 100 [GenEval prompts](../../../../evaluation/geneval/) and score the images on CPU.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model flux_turbo_alpha
```

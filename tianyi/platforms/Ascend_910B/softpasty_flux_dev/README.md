# Softpasty FLUX Dev on Ascend 910B

Use [FLUX.1-dev](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev) with the [LoRA from Hugging Face](https://huggingface.co/alvdansen/softpasty-flux-dev) and [A100 settings](../../../models/softpasty_flux_dev/config.json).

```bash
bash tianyi/platforms/Ascend_910B/softpasty_flux_dev/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/softpasty_flux_dev/bench.png
```

Run the first 100 [GenEval prompts](../../../../evaluation/geneval/) and score the images on CPU.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model softpasty_flux_dev
```

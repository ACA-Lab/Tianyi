# Stable Diffusion Logo Fine-Tune on Ascend 910B

The runner downloads [Stable Diffusion Logo Fine-Tune](https://huggingface.co/nicky007/stable-diffusion-logo-fine-tuned) and uses the [A100 sampling settings](../../../models/logo_finetune/config.json).

```bash
bash tianyi/platforms/Ascend_910B/logo_finetune/run.sh --prompt 'A simple mountain logo in navy and gold' --seed 42 --output /outputs/logo_finetune.png
```

Score the first 100 [GenEval prompts](../../../../evaluation/geneval/) on CPU.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model logo_finetune
```

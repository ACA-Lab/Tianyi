# Plat Diffusion on Ascend 910B

The runner downloads [Plat Diffusion](https://huggingface.co/p1atdev/plat-diffusion) and uses the [A100 sampling settings](../../../models/plat_diffusion/config.json).

```bash
bash tianyi/platforms/Ascend_910B/plat_diffusion/run.sh --prompt 'A train crossing a bridge at sunset' --seed 42 --output /outputs/plat_diffusion.png
```

Score the first 100 [GenEval prompts](../../../../evaluation/geneval/) on CPU.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model plat_diffusion
```

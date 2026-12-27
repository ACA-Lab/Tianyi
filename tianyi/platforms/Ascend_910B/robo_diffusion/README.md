# Robo Diffusion on Ascend 910B

The runner downloads [Robo Diffusion](https://huggingface.co/nousr/robo-diffusion) and uses the [A100 sampling settings](../../../models/robo_diffusion/config.json).

```bash
bash tianyi/platforms/Ascend_910B/robo_diffusion/run.sh --prompt 'A photo of a nousr robot watering flowers' --seed 42 --output /outputs/robo_diffusion.png
```

Score the first 100 [GenEval prompts](../../../../evaluation/geneval/) on CPU.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model robo_diffusion
```

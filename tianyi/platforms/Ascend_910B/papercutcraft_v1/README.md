# PaperCutCraft v1 on Ascend 910B

The runner downloads [PaperCutCraft v1](https://huggingface.co/OlafII/papercutcraft-v1) and uses the [A100 sampling settings](../../../models/papercutcraft_v1/config.json).

```bash
bash tianyi/platforms/Ascend_910B/papercutcraft_v1/run.sh --prompt 'A layered paper cutout of a mountain lake' --seed 42 --output /outputs/papercutcraft_v1.png
```

Score the first 100 [GenEval prompts](../../../../evaluation/geneval/) on CPU.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model papercutcraft_v1
```

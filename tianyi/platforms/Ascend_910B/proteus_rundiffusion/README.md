# Proteus RunDiffusion on Ascend 910B

Use the [checkpoint](https://huggingface.co/dataautogpt3/Proteus-RunDiffusion) with the [A100 settings](../../../models/proteus_rundiffusion/config.json).

```bash
bash tianyi/platforms/Ascend_910B/proteus_rundiffusion/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/proteus_rundiffusion/bench.png
```

Run the first 100 [GenEval prompts](../../../../evaluation/geneval/) and score the images on CPU.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model proteus_rundiffusion
```

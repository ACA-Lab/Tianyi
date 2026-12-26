# Proteus v0.1 on Ascend 910B

Use the [checkpoint](https://huggingface.co/dataautogpt3/ProteusV0.1) with the [A100 settings](../../../models/proteus_v0_1/config.json).

```bash
bash tianyi/platforms/Ascend_910B/proteus_v0_1/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/proteus_v0_1/bench.png
```

Run the first 100 [GenEval prompts](../../../../evaluation/geneval/) and score the images on CPU.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model proteus_v0_1
```

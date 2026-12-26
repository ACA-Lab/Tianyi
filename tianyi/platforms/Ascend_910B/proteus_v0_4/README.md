# Proteus v0.4 on Ascend 910B

Use the [checkpoint](https://huggingface.co/dataautogpt3/ProteusV0.4) and [VAE](https://huggingface.co/madebyollin/sdxl-vae-fp16-fix) with the [A100 settings](../../../models/proteus_v0_4/config.json).

```bash
bash tianyi/platforms/Ascend_910B/proteus_v0_4/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/proteus_v0_4/bench.png
```

Run the first 100 [GenEval prompts](../../../../evaluation/geneval/) and score the images on CPU.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model proteus_v0_4
```

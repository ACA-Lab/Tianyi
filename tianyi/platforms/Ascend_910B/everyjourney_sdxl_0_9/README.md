# EveryJourney SDXL 0.9 on Ascend 910B

[EveryJourney SDXL 0.9](https://huggingface.co/thehive/everyjourney-sdxl-0.9-finetuned/tree/31d50441951d0012287d1045754115de4f7dd0ce) generates a 1024 × 1024 image in 30 Euler steps at guidance 7.

```bash
bash tianyi/platforms/Ascend_910B/everyjourney_sdxl_0_9/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

The first 100 [GenEval prompts](../../../../evaluation/geneval/) scored **0.825**.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model everyjourney_sdxl_0_9
```

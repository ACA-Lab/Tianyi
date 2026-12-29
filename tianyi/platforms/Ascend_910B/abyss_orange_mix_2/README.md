# AbyssOrangeMix2 on Ascend 910B

Generate a 512 × 512 image with the [Hugging Face checkpoint](https://huggingface.co/WarriorMama777/AbyssOrangeMix2/tree/a2427a3bfcf8b3a9e47e4eb67ddb307040f01d83) and [A100 settings](../../../models/abyss_orange_mix_2/config.json).

```bash
bash tianyi/platforms/Ascend_910B/abyss_orange_mix_2/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

The first 100 [GenEval prompts](../../../../evaluation/geneval/) scored **0.69375**.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model abyss_orange_mix_2
```

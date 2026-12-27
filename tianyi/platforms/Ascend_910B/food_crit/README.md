# Food Crit on Ascend 910B

Generate a 512 × 512 image with the [Hugging Face checkpoint](https://huggingface.co/plasmo/food-crit) and [A100 settings](../../../models/food_crit/config.json).

```bash
bash tianyi/platforms/Ascend_910B/food_crit/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/food_crit/bench.png
```

Run the first 100 [GenEval prompts](../../../../evaluation/geneval/) and score the images on CPU.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model food_crit
```

# Biriyani Food on Ascend 910B

Generate a 512 × 512 image with the [Hugging Face checkpoint](https://huggingface.co/ashiqabdulkhader/biriyani-food) and [A100 settings](../../../models/biriyani_food/config.json).

```bash
bash tianyi/platforms/Ascend_910B/biriyani_food/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/biriyani_food/bench.png
```

Run the first 100 [GenEval prompts](../../../../evaluation/geneval/) and score the images on CPU.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model biriyani_food
```

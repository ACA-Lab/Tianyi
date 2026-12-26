# Shoe Generator on Ascend 910B

Generate one image with the [Hugging Face checkpoint](https://huggingface.co/Apocalypse-19/shoe-generator) and [A100 settings](../../../models/shoe_generator/config.json).

```bash
bash tianyi/platforms/Ascend_910B/shoe_generator/run.sh --seed 42 --output-dir /outputs/shoe_generator
```

Evaluate seeds 42–141 against 300 [UT Zappos shoe photos](https://huggingface.co/datasets/XuVV/ut-zappos-rl) with Clean-FID on CPU.

```bash
python3 -m evaluation.clean_fid.evaluate_ascend910b --model shoe_generator
```

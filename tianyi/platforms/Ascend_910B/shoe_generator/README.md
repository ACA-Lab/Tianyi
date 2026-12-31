# Shoe Generator on Ascend 910B

Generate one 128 × 128 image at a time with the [Shoe Generator checkpoint](https://huggingface.co/Apocalypse-19/shoe-generator) and 1,000 FP32 steps.

```bash
bash tianyi/platforms/Ascend_910B/shoe_generator/run.sh --seed 42 --output-dir /outputs/shoe_generator
```

Compute Clean-FID and KID for seeds 42–141 against 300 [UT Zappos shoe photos](https://huggingface.co/datasets/XuVV/ut-zappos-rl). Inception runs on 910B in FP32.

```bash
python3 -m evaluation.clean_fid.evaluate_ascend910b --model shoe_generator
```

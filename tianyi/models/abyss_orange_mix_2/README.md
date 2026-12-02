# AbyssOrangeMix2

The archived A100 run loaded the released Diffusers checkpoint in FP16. It generated 512 × 512 images with 50 PNDM steps, guidance scale 7.5, an empty negative prompt and a seeded CPU generator. [Model release](https://huggingface.co/WarriorMama777/AbyssOrangeMix2/tree/a2427a3bfcf8b3a9e47e4eb67ddb307040f01d83) · [Generation settings](config.json)

```bash
bash tianyi/models/abyss_orange_mix_2/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/abyss_orange_mix_2/bench.png
```

Run all 100 GenEval prompts from the repository root. The archived score was **0.6875**, with 74 of 80 single-object prompts and 9 of 20 two-object prompts correct. [GenEval protocol](../../../evaluation/geneval/README.md)

```bash
python3 evaluation/geneval/evaluate.py --model abyss_orange_mix_2
```

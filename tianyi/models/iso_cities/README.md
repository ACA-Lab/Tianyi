# isoCities

The A100 evaluation uses the author's Diffusers checkpoint with float16 weights and its PNDM scheduler. Each 512 × 512 image is generated in 50 denoising steps with guidance scale 7.5 and a seeded CPU random generator. [Published model](https://huggingface.co/Astroboy/isoCities/tree/f8ad7c4fc44acce2e1385924db3d7f5a5a2ca5b7) · [Configuration](config.json)

Generate one image from the repository root.

```bash
bash tianyi/models/iso_cities/run.sh --prompt 'an isometric city' --seed 42 --output outputs/iso_cities/sample.png
```

Run the complete 100-image evaluation.

```bash
python3 evaluation/geneval/evaluate.py --model iso_cities
```

The archived GenEval score is **0.61875**. The evaluator accepted 79 of 80 single-object prompts and 5 of 20 two-object prompts. The score is the mean of those two category accuracies. [Evaluation script](../../../evaluation/geneval/evaluate.py)

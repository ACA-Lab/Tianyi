# Biriyani Food

The A100 evaluation uses the author's Diffusers checkpoint with float16 weights and its PNDM scheduler. Each 512 × 512 image is generated in 50 denoising steps with guidance scale 7.5 and a seeded CPU random generator. [Published model](https://huggingface.co/ashiqabdulkhader/biriyani-food/tree/79319db1bbfed93b5c5f90dc4c2f245d46bfcdff) · [Configuration](config.json)

Generate one image from the repository root.

```bash
bash tianyi/models/biriyani_food/run.sh --prompt 'an image of biriyani' --seed 42 --output outputs/biriyani_food/sample.png
```

Run the complete 100-image evaluation.

```bash
python3 evaluation/geneval/evaluate.py --model biriyani_food
```

The archived GenEval score is **0.575**. The evaluator accepted 76 of 80 single-object prompts and 4 of 20 two-object prompts. The score is the mean of those two category accuracies. [Evaluation script](../../../evaluation/geneval/evaluate.py)

# Shiba Dog

The A100 evaluation uses the author's Diffusers checkpoint with float16 weights and its PNDM scheduler. Each 512 × 512 image is generated in 50 denoising steps with guidance scale 7.5 and a seeded CPU random generator. [Published model](https://huggingface.co/ashiqabdulkhader/shiba-dog/tree/054df998788d366a9f0f8e674d8f277d422f972c) · [Configuration](config.json)

Generate one image from the repository root.

```bash
bash tianyi/models/shiba_dog/run.sh --prompt 'a photo of a Shiba Inu' --seed 42 --output outputs/shiba_dog/sample.png
```

Run the complete 100-image evaluation.

```bash
python3 evaluation/geneval/evaluate.py --model shiba_dog
```

The archived GenEval score is **0.64375**. The evaluator accepted 79 of 80 single-object prompts and 6 of 20 two-object prompts. The score is the mean of those two category accuracies. [Evaluation script](../../../evaluation/geneval/evaluate.py)

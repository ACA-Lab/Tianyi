# Pony Diffusion

The A100 evaluation uses the author's Diffusers checkpoint with float16 weights and its PNDM scheduler. Each 512 × 512 image is generated in 50 denoising steps with guidance scale 7.5 and a seeded CPU random generator. [Published model](https://huggingface.co/AstraliteHeart/pony-diffusion/tree/7e5678cde31921f43252c69eaf461c1ae9d674ca) · [Configuration](config.json)

Generate one image from the repository root.

```bash
bash tianyi/models/pony_diffusion/run.sh --prompt 'a photo of a bench' --seed 42 --output outputs/pony_diffusion/sample.png
```

Run the complete 100-image evaluation.

```bash
python3 evaluation/geneval/evaluate.py --model pony_diffusion
```

The archived GenEval score is **0.5875**. The evaluator accepted 74 of 80 single-object prompts and 5 of 20 two-object prompts. The score is the mean of those two category accuracies. [Evaluation script](../../../evaluation/geneval/evaluate.py)

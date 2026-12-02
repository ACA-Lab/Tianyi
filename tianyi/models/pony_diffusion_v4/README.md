# Pony Diffusion v4

The A100 evaluation uses the author's Diffusers checkpoint with float16 weights and its PNDM scheduler. Each 512 × 512 image is generated in 50 denoising steps with guidance scale 7.5 and a seeded CPU random generator. [Published model](https://huggingface.co/AstraliteHeart/pony-diffusion-v4/tree/4156bc09b1f63d583ece5869c1e9f66a6a1ec771) · [Configuration](config.json)

Generate one image from the repository root.

```bash
bash tianyi/models/pony_diffusion_v4/run.sh --prompt 'a photo of a bench' --seed 42 --output outputs/pony_diffusion_v4/sample.png
```

Run the complete 100-image evaluation.

```bash
python3 evaluation/geneval/evaluate.py --model pony_diffusion_v4
```

The archived GenEval score is **0.64375**. The evaluator accepted 75 of 80 single-object prompts and 7 of 20 two-object prompts. The score is the mean of those two category accuracies. [Evaluation script](../../../evaluation/geneval/evaluate.py)

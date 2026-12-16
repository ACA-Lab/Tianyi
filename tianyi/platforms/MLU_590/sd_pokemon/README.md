# Stable Diffusion Pokémon on MLU590

Lambda’s Stable Diffusion fine-tune turns text prompts into creature illustrations.
The UNet, text encoder and VAE run in FP16.
GroupNorm computes the mean, centered variance and affine transform in FP32 before returning FP16 activations.

## Inference

Run from the repository root. The first run downloads the
[checkpoint](https://huggingface.co/lambda/sd-pokemon-diffusers/tree/0e06bf46e55daafe3f19b16943492e3505c62030) from Hugging Face.
The [A100 configuration](../../../models/sd_pokemon/config.json) sets
512 × 512 resolution, 50 PNDM steps and guidance 7.5. Both platforms
generate the initial noise on the CPU.

```bash
bash tianyi/platforms/MLU_590/sd_pokemon/run.sh \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/sd_pokemon/bench.png
```

## Evaluation

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model sd_pokemon
```

[GenEval](../../../../evaluation/geneval/README.md) uses 100 prompts with seeds 42–141.
The CPU evaluator averages the accuracies for 80 single-object and 20 two-object prompts.
Both platforms scored **0.11875**. Two prompts had different verdicts.

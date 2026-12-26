# Pokémon Stable Diffusion on MLU590

This Stable Diffusion fine-tune generates 512 × 512 illustrations from text.
The UNet, text encoder and VAE run in FP16.
GroupNorm computes the mean, centered variance and affine transform in FP32 before returning FP16 activations.

## Inference

Run from the repository root. The first run downloads the
[checkpoint](https://huggingface.co/justinpinkney/pokemon-stable-diffusion/tree/811e00e56197502276d73ee1bc7e072b55a007e9) from Hugging Face.
The [A100 configuration](../../../models/pokemon_stable_diffusion/config.json) sets
512 × 512 resolution, 50 PNDM steps and guidance 7.5. Both platforms
generate the initial noise on the CPU.

```bash
bash tianyi/platforms/MLU_590/pokemon_stable_diffusion/run.sh \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/pokemon_stable_diffusion/bench.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) uses all 553 prompts with seeds 42–594. The score is the mean accuracy across the six categories.

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model pokemon_stable_diffusion --full
```

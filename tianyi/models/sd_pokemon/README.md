# Stable Diffusion Pokémon

Generate a single image on an A100.

```sh
bash tianyi/models/sd_pokemon/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/sd_pokemon/bench.png
```

The archived run loaded the Diffusers components in FP16, including the bundled VAE. It used 50 steps, guidance scale 7.5, PNDMScheduler and a CPU random generator for 512 × 512 images. [Published model](https://huggingface.co/lambda/sd-pokemon-diffusers/tree/0e06bf46e55daafe3f19b16943492e3505c62030) · [Inference settings](config.json)

The author identifies this repository as the Diffusers release of the same Pokémon model published by Justin Pinkney. The archived GenEval runs for these two releases produced identical images for all 100 prompts. [Author's release notes](https://huggingface.co/justinpinkney/pokemon-stable-diffusion/blob/811e00e56197502276d73ee1bc7e072b55a007e9/README.md) · [Original release](../pokemon_stable_diffusion/)

Run all 100 GenEval prompts and score the outputs.

```sh
python3 evaluation/geneval/evaluate.py --model sd_pokemon
```

The archived results give 19/80 correct single-object prompts and 0/20 correct two-object prompts. The mean of the two category accuracies is **0.11875**. [GenEval protocol](../../../evaluation/geneval/README.md)

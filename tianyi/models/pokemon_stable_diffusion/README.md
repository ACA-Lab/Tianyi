# Pokémon Stable Diffusion

This fine-tune generates Pokémon-style illustrations from text prompts. The first run downloads the weights from Hugging Face.

```sh
bash tianyi/models/pokemon_stable_diffusion/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/pokemon_stable_diffusion/bench.png
```

The launcher loads the Diffusers components in FP16, including the bundled VAE. It uses 50 PNDM steps and guidance 7.5 at 512 × 512. The CPU generates the initial noise. [Published model](https://huggingface.co/justinpinkney/pokemon-stable-diffusion/tree/811e00e56197502276d73ee1bc7e072b55a007e9) · [Inference settings](config.json)

## Evaluation

[GenEval](../../../evaluation/geneval/README.md) uses all 553 prompts with seeds 42–594. The score is the mean accuracy across the six categories.

```sh
python3 evaluation/geneval/evaluate.py --model pokemon_stable_diffusion --full
```

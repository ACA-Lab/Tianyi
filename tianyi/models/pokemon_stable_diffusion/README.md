# Pokémon Stable Diffusion

Generate a single image on an A100.

```sh
bash tianyi/models/pokemon_stable_diffusion/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/pokemon_stable_diffusion/bench.png
```

The archived run loaded the Diffusers components in FP16, including the bundled VAE. It used 50 steps, guidance scale 7.5, PNDMScheduler and a CPU random generator for 512 × 512 images. [Published model](https://huggingface.co/justinpinkney/pokemon-stable-diffusion/tree/811e00e56197502276d73ee1bc7e072b55a007e9) · [Inference settings](config.json)

Run all 100 GenEval prompts and score the outputs.

```sh
python3 evaluation/geneval/evaluate.py --model pokemon_stable_diffusion
```

The archived results give 19/80 correct single-object prompts and 0/20 correct two-object prompts. The mean of the two category accuracies is **0.11875**. [GenEval protocol](../../../evaluation/geneval/README.md)

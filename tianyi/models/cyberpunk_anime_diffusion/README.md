# Cyberpunk Anime Diffusion

Generate a single image on an A100.

```sh
bash tianyi/models/cyberpunk_anime_diffusion/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/cyberpunk_anime_diffusion/bench.png
```

The archived run loaded the Diffusers components in FP16, including the bundled VAE. It used 50 steps, guidance scale 7.5, PNDMScheduler and a CPU random generator for 512 × 512 images. [Published model](https://huggingface.co/DGSpitzer/Cyberpunk-Anime-Diffusion/tree/2b6407002b73374e6864d3647f4eb9659bca36a9) · [Inference settings](config.json)

Run all 100 GenEval prompts and score the outputs.

```sh
python3 evaluation/geneval/evaluate.py --model cyberpunk_anime_diffusion
```

The archived results give 71/80 correct single-object prompts and 8/20 correct two-object prompts. The mean of the two category accuracies is **0.64375**. [GenEval protocol](../../../evaluation/geneval/README.md)

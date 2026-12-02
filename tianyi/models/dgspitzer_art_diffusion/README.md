# DGSpitzer Art Diffusion

Generate a single image on an A100.

```sh
bash tianyi/models/dgspitzer_art_diffusion/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/dgspitzer_art_diffusion/bench.png
```

The archived run loaded the Diffusers components in FP16, including the bundled VAE. It used 50 steps, guidance scale 7.5, PNDMScheduler and a CPU random generator for 512 × 512 images. [Published model](https://huggingface.co/DGSpitzer/DGSpitzer-Art-Diffusion/tree/a58069e63fe8c5d7645dea306d20061e9f8854ff) · [Inference settings](config.json)

Run all 100 GenEval prompts and score the outputs.

```sh
python3 evaluation/geneval/evaluate.py --model dgspitzer_art_diffusion
```

The archived results give 73/80 correct single-object prompts and 5/20 correct two-object prompts. The mean of the two category accuracies is **0.58125**. [GenEval protocol](../../../evaluation/geneval/README.md)

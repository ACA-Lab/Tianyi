# Artstation Diffusion

Generate a single image on an A100.

```sh
bash tianyi/models/artstation_diffusion/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/artstation_diffusion/bench.png
```

The archived run loaded the Diffusers components in FP16, including the bundled VAE. It used 50 steps, guidance scale 7.5, PNDMScheduler and a CPU random generator for 512 × 512 images. [Published model](https://huggingface.co/hakurei/artstation-diffusion/tree/0686c531f78cd67793ce766bcca4e9f13e798309) · [Inference settings](config.json)

Run all 100 GenEval prompts and score the outputs.

```sh
python3 evaluation/geneval/evaluate.py --model artstation_diffusion
```

The archived results give 69/80 correct single-object prompts and 3/20 correct two-object prompts. The mean of the two category accuracies is **0.50625**. [GenEval protocol](../../../evaluation/geneval/README.md)

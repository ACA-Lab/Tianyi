# Archer Diffusion

Generate a single image on an A100.

```sh
bash tianyi/models/archer_diffusion/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/archer_diffusion/bench.png
```

The archived run loaded the Diffusers components in FP16, including the bundled VAE. It used 50 steps, guidance scale 7.5, PNDMScheduler and a CPU random generator for 512 × 512 images. [Published model](https://huggingface.co/nitrosocke/archer-diffusion/tree/e8c782c846f95297d8dc73f08d3a38f3bdd11caf) · [Inference settings](config.json)

Run all 100 GenEval prompts and score the outputs.

```sh
python3 evaluation/geneval/evaluate.py --model archer_diffusion
```

The archived results give 78/80 correct single-object prompts and 9/20 correct two-object prompts. The mean of the two category accuracies is **0.7125**. [GenEval protocol](../../../evaluation/geneval/README.md)

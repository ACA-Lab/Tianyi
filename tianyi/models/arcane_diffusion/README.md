# Arcane Diffusion

Generate a single image on an A100.

```sh
bash tianyi/models/arcane_diffusion/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/arcane_diffusion/bench.png
```

The archived run loaded the Diffusers components in FP16, including the bundled VAE. It used 50 steps, guidance scale 7.5, LMSDiscreteScheduler and a CPU random generator for 512 × 512 images. [Published model](https://huggingface.co/nitrosocke/Arcane-Diffusion/tree/c7d9af168e4885816a62e50f2c5dfb38419f0cb3) · [Inference settings](config.json)

Run all 100 GenEval prompts and score the outputs.

```sh
python3 evaluation/geneval/evaluate.py --model arcane_diffusion
```

The archived results give 75/80 correct single-object prompts and 5/20 correct two-object prompts. The mean of the two category accuracies is **0.59375**. [GenEval protocol](../../../evaluation/geneval/README.md)

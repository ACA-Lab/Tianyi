# Microscopic Diffusion

Generate a single image on an A100.

```sh
bash tianyi/models/microscopic_diffusion/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/microscopic_diffusion/bench.png
```

The archived run loaded the Diffusers components in FP16, including the bundled VAE. It used 50 steps, guidance scale 7.5, PNDMScheduler and a CPU random generator for 512 × 512 images. [Published model](https://huggingface.co/Fictiverse/Stable_Diffusion_Microscopic_model/tree/ce0b13ae475f042b467d0b1e9ddfb2d68f09cafb) · [Inference settings](config.json)

Run all 100 GenEval prompts and score the outputs.

```sh
python3 evaluation/geneval/evaluate.py --model microscopic_diffusion
```

The archived results give 67/80 correct single-object prompts and 3/20 correct two-object prompts. The mean of the two category accuracies is **0.49375**. [GenEval protocol](../../../evaluation/geneval/README.md)

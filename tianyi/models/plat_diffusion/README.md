# Plat Diffusion

Generate a single image on an A100.

```sh
bash tianyi/models/plat_diffusion/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/plat_diffusion/bench.png
```

The archived run loaded the Diffusers components in FP16, including the bundled VAE. It used 50 steps, guidance scale 7.5, DDIMScheduler and a CPU random generator for 512 × 512 images. [Published model](https://huggingface.co/p1atdev/plat-diffusion/tree/ad36c1566e3f540fba01738d9f0113bdbe8c91e2) · [Inference settings](config.json)

Run all 100 GenEval prompts and score the outputs.

```sh
python3 evaluation/geneval/evaluate.py --model plat_diffusion
```

The archived results give 37/80 correct single-object prompts and 1/20 correct two-object prompts. The mean of the two category accuracies is **0.25625**. [GenEval protocol](../../../evaluation/geneval/README.md)
